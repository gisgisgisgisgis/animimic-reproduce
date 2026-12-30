"""Merge joints of a fitted rig into their parents (the advisor's 2026-11-26 idea: start dense, merge what is not needed).

In this rig's forward kinematics a joint rotates about its own rest position and its children hang from it by
rest offsets. Setting joint j's local rotation to identity and its local translation to zero therefore moves j's
vertices exactly with j's parent, and j's children exactly as if they hung from that parent. So merging j into its
parent is the same as freezing j at the identity, and the cost of merging is how far the surface moves when j is
frozen. No change to the skeleton or the skin is needed during fitting; `merged_rig` builds the smaller rig after.

Costs are measured on the posed surface, in units of the normalized mesh (longest side 1), so 0.005 is 0.5% of
the model's size.
"""
from dataclasses import dataclass

import torch

from .losses import point_positions
from .rig import IDENTITY_6D, Rig, forward_kinematics, linear_blend_skinning


@torch.no_grad()
def posed(rig: Rig, verts, r6d, t, frozen):
    r6d, t = r6d.clone(), t.clone()
    r6d[:, frozen] = torch.tensor(IDENTITY_6D, device=r6d.device, dtype=r6d.dtype)
    t[:, frozen] = 0.0
    A_r, A_t = forward_kinematics(rig, r6d, t)
    return linear_blend_skinning(rig, verts, A_r, A_t)


@torch.no_grad()
def merge_costs(rig: Rig, verts, r6d, t, frozen, candidates, quantile=1.0):
    """For every candidate joint: how far the surface moves (max over frames of the vertex-displacement quantile)
    if it is frozen too. frozen: (K,) bool, joints already merged."""
    base = posed(rig, verts, r6d, t, frozen)
    costs = {}
    for j in candidates:
        f = frozen.clone()
        f[j] = True
        d = (posed(rig, verts, r6d, t, f) - base).norm(dim=-1)  # (T, V)
        q = d.max(-1).values if quantile >= 1.0 else torch.quantile(d, quantile, dim=-1)
        costs[j] = float(q.max())
    return costs


@torch.no_grad()
def greedy_merge(rig: Rig, verts, r6d, t, frozen, tol, keep_at_least=1, log=print):
    """Freeze joints one at a time, cheapest first, re-measuring after each, while the cheapest costs less than tol.
    Roots are never merged. Each cost is measured from the current (already merged) surface, so the total drift
    from the unmerged fit can exceed tol; it is reported. Returns the new frozen mask and the merge order."""
    frozen = frozen.clone()
    start = posed(rig, verts, r6d, t, frozen)
    order = []
    while True:
        alive = [j for j, p in enumerate(rig.parents) if p >= 0 and not frozen[j]]
        if int((~frozen).sum()) <= keep_at_least or not alive:
            break
        costs = merge_costs(rig, verts, r6d, t, frozen, alive)
        j = min(costs, key=costs.get)
        if costs[j] >= tol:
            break
        frozen[j] = True
        order.append((j, costs[j]))
    drift = float((posed(rig, verts, r6d, t, frozen) - start).norm(dim=-1).max())
    log(f"merged {len(order)} joints (tol {tol}), {int((~frozen).sum())} left, largest total drift {drift:.4f}")
    return frozen, order, drift


def live_parent(parents, frozen, j):
    """The nearest ancestor of j that is not frozen."""
    p = parents[j]
    while p >= 0 and frozen[p]:
        p = parents[p]
    return p


def merged_rig(rig: Rig, frozen):
    """The smaller rig: frozen joints removed, children re-parented to the nearest live ancestor, skin weights given
    to the nearest live ancestor. Returns the rig and the kept joint indices (new index i = old index keep[i])."""
    frozen = [bool(x) for x in frozen]
    keep = [j for j in range(rig.num_joints) if not frozen[j]]
    new = {old: i for i, old in enumerate(keep)}
    owner = [j if not frozen[j] else live_parent(rig.parents, frozen, j) for j in range(rig.num_joints)]
    parents = [-1 if rig.parents[j] < 0 else new[live_parent(rig.parents, frozen, j)] for j in keep]
    remap = torch.tensor([new[owner[j]] for j in range(rig.num_joints)], device=rig.skin_idx.device)
    names = None if rig.names is None else [rig.names[j] for j in keep]
    return Rig(rig.joints[keep], parents, remap[rig.skin_idx], rig.skin_w, names), keep


# ---- Merging by the video loss (not by surface motion) ----------------------------------------------------------
# The cost of merging joint j is how much the Stage 1 data terms (track, depth, mask, rgb, with the Stage 1 weights)
# rise when j is frozen at the current fit, without refitting the other joints ("quick screen"; refitting would
# let the rest compensate, so this overestimates the cost). The per-frame rise is summarized by the mean of its
# top-k frames, so a joint that matters in only a few frames (a jaw that opens once) is not averaged away.
# Joints the video cannot see cost about zero and are merged first; check other views (see the TODO list).


@dataclass
class VideoTerms:
    renderer: object
    faces: torch.Tensor
    camera: object
    tracks: object
    z_target: torch.Tensor  # (T, N) or None
    mask: torch.Tensor  # (T, H, W)
    rgb: torch.Tensor  # (T, H, W, 3)
    w: dict  # weights of track, depth, mask, rgb (and focus)
    depth_mode: str = "points"
    focus: torch.Tensor = None  # (T, H, W) or None: the Stage 1 w_focus region


def focus_loss(rgb, mask, rgb_t, mask_t, focus):
    """Per frame: |mask error| + |colour error| (channel mean) averaged over the focus pixels. (B,) ; 0 where a frame
    has no focus pixel."""
    n = focus.flatten(1).sum(1).clamp_min(1.0)
    err = (mask - mask_t).abs()
    if rgb is not None:
        err = err + (rgb - rgb_t).abs().mean(-1)
    return (err * focus).flatten(1).sum(1) / n


def frame_video_loss(verts, vt: VideoTerms, chunk=4, frames=None, grad=False):
    """The Stage 1 data terms of every frame, weighted as in Stage 1. verts: (T', V, 3) posed at `frames` (default:
    all T frames). Returns (T',). grad=True keeps the graph (for joint_gradients)."""
    with torch.set_grad_enabled(grad):
        idx = slice(None) if frames is None else frames
        tr = vt.tracks
        xy, z = vt.camera.project(point_positions(verts, vt.faces, tr.face, tr.bary))
        vis = tr.visible[idx].to(verts.dtype)
        count = vis.sum(1).clamp_min(1.0)
        err = (xy - tr.xy[idx]).norm(dim=-1) / vt.camera.image_size
        total = vt.w["track"] * (err * vis).sum(1) / count
        if vt.z_target is not None and vt.w.get("depth", 0) > 0:
            dz = (z - vt.z_target[idx]) * vis
            if vt.depth_mode == "mean":
                total = total + vt.w["depth"] * (dz.sum(1) / count).abs()
            else:
                total = total + vt.w["depth"] * dz.abs().sum(1) / count
        mask_t, rgb_t = vt.mask[idx], vt.rgb[idx]
        parts = []
        for s in range(0, verts.shape[0], chunk):
            rgb, mask = vt.renderer(verts[s:s + chunk])
            part = vt.w["mask"] * (mask - mask_t[s:s + chunk]).abs().flatten(1).mean(1)
            if rgb is not None:
                part = part + vt.w["rgb"] * (rgb - rgb_t[s:s + chunk]).abs().flatten(1).mean(1)
            if vt.focus is not None and vt.w.get("focus", 0) > 0:
                part = part + vt.w["focus"] * focus_loss(rgb, mask, rgb_t[s:s + chunk], mask_t[s:s + chunk],
                                                         vt.focus[idx][s:s + chunk])
            parts.append(part)
        return total + torch.cat(parts)


def topk_mean(x, k):
    return x.topk(min(max(int(k), 1), x.numel())).values.mean()


@torch.no_grad()
def loss_merge_costs(rig: Rig, verts, r6d, t, frozen, candidates, vt: VideoTerms, base, topk):
    """For every candidate joint: the rise of the per-frame video loss when it is frozen too (top-k frame mean)."""
    costs = {}
    for j in candidates:
        f = frozen.clone()
        f[j] = True
        costs[j] = float(topk_mean(frame_video_loss(posed(rig, verts, r6d, t, f), vt) - base, topk))
    return costs


def pixel_error(rgb, mask, rgb_t, mask_t):
    err = (mask - mask_t).abs()
    if rgb is not None:
        err = err + (rgb - rgb_t).abs().mean(-1)
    return err


@torch.no_grad()
def local_merge_costs(rig: Rig, verts, r6d, t, frozen, candidates, vt: VideoTerms, topk, changed=0.02, min_px=16,
                      chunk=4):
    """For every candidate joint: how much its freezing raises the per-pixel colour + mask error where it acts. Per
    frame, the error rise summed over the pixels whose render changes (colour by > `changed`, or mask by > 0.25),
    divided by their count (at least min_px, so a joint that moves a few pixels costs little); top-k frame mean."""
    T = r6d.shape[0]
    base_v = posed(rig, verts, r6d, t, frozen)
    base = [vt.renderer(base_v[s:s + chunk]) for s in range(0, T, chunk)]
    costs = {}
    for j in candidates:
        f = frozen.clone()
        f[j] = True
        v = posed(rig, verts, r6d, t, f)
        per = []
        for k, s in enumerate(range(0, T, chunk)):
            rgb_b, mask_b = base[k]
            rgb, mask = vt.renderer(v[s:s + chunk])
            rgb_t, mask_t = vt.rgb[s:s + chunk], vt.mask[s:s + chunk]
            rise = pixel_error(rgb, mask, rgb_t, mask_t) - pixel_error(rgb_b, mask_b, rgb_t, mask_t)
            moved = (mask - mask_b).abs() > 0.25
            if rgb is not None:
                moved |= (rgb - rgb_b).abs().mean(-1) > changed
            n = moved.flatten(1).sum(1).clamp_min(min_px)
            per.append((rise * moved).flatten(1).sum(1) / n)
        costs[j] = float(topk_mean(torch.cat(per), topk))
    return costs


def pick_batch(costs, parents, tau, max_n):
    """Cheapest joints with cost < tau, at most max_n, never a joint together with its parent (their costs were
    measured one at a time, so a chain merged at once could cost much more than either)."""
    picked = []
    for j in sorted(costs, key=costs.get):
        if costs[j] >= tau or len(picked) >= max_n:
            break
        if parents[j] in picked or any(parents[p] == j for p in picked):
            continue
        picked.append(j)
    return picked


def joint_gradients(rig: Rig, verts, r6d, t, frozen, vt: VideoTerms, chunk=4):
    """How strongly the video loss pulls on each joint's rotation at the current fit, frozen joints included (they sit
    at the identity): sqrt of the summed squared gradient of the per-frame video loss over frames. A frozen joint with
    a large gradient is one the video would like to move: a candidate to grow back."""
    T = r6d.shape[0]
    g = torch.zeros(rig.num_joints, device=r6d.device, dtype=torch.float64)
    base = r6d.detach().clone()
    base[:, frozen] = torch.tensor(IDENTITY_6D, device=r6d.device, dtype=r6d.dtype)
    tt = t.detach().clone()
    tt[:, frozen] = 0.0
    for s in range(0, T, chunk):
        fr = torch.arange(s, min(s + chunk, T), device=r6d.device)
        r = base[fr].clone().requires_grad_(True)
        A_r, A_t = forward_kinematics(rig, r, tt[fr])
        loss = frame_video_loss(linear_blend_skinning(rig, verts, A_r, A_t), vt, chunk, frames=fr, grad=True).sum()
        (gr,) = torch.autograd.grad(loss, r)
        g += gr.double().pow(2).sum((0, 2))
    return g.sqrt()

"""Stage 1: optimize joint rotations and translations against the reference video (paper Sec. 3.1)."""
from dataclasses import asdict, dataclass

import torch

from .losses import (
    depth_loss, mean_depth_loss, normalize_depth_targets, point_positions, pose_regularization, smooth_loss, track_loss,
)
from .legs import lateral_axis, leg_joints, out_of_plane_deg, project_to_hinge, split_legs
from .merge import VideoTerms, frame_video_loss, greedy_merge, loss_merge_costs, pick_batch, posed
from .render import build_renderer
from .rig import IDENTITY_6D, forward_kinematics, identity_pose, linear_blend_skinning
from .sequence import Sequence


@dataclass
class Stage1Config:
    iters: int = 3000
    lr: float = 1e-3  # stated in the paper
    batch_frames: int = 4  # frames rendered per iteration; assumption
    # The paper does not publish these weights or thresholds.
    w_rgb: float = 1.0
    w_mask: float = 1.0
    w_track: float = 10.0
    w_depth: float = 1.0
    w_smooth: float = 10.0
    w_reg: float = 1.0
    rot_max: float = 1.0  # threshold on 6D offsets
    trans_max: float = 0.05  # threshold in units of the normalized mesh
    depth_norm: str = "first_frame"
    depth_mode: str = "points"  # points: Eq. 8 per tracked point. mean: only each frame's mean depth.
    sigma: float = 1e-4  # rasterizer edge softness for L_rgb and L_mask
    # Not in the paper: keep every mesh edge near its rest length (squared relative change). Stops leaf
    # joints that few tracks constrain (snout tip, ear tips, paws) from twisting the surface around them.
    w_rigid: float = 0.0
    # Not in the paper (advisor, 2026-11-26): start from a dense rig and merge joints during the fit. At iteration
    # merge_at (-1 = off) the joints whose merge moves the surface least are merged one at a time (animamimic/
    # merge.py) until merge_to joints are left or the next merge would move the surface by merge_tol or more
    # (normalized units; 0 = no tolerance limit). A merged joint is held at the identity from then on, which is
    # exactly the same as giving its vertices and children to its parent.
    merge_at: int = -1
    merge_to: int = 0
    merge_tol: float = 0.0
    # merge_by="loss" (not in the paper): from merge_at on, merge in rounds by the rise of the video loss
    # (animamimic/merge.py, quick screen without refitting). Each round merges the cheapest joints whose rise is
    # below merge_eps x the mean per-frame video loss at merge_at (at most merge_batch of the live joints, at least
    # one), then refits for merge_refit iterations. It stops when no joint is cheap enough, or rolls the last round
    # back and stops if the refitted video loss is more than merge_eps_total above that reference. After it stops,
    # the fit runs iters - merge_at more iterations, as many as after a motion merge.
    merge_by: str = "motion"
    merge_eps: float = 0.02
    merge_eps_total: float = 0.05
    merge_refit: int = 100
    merge_batch: float = 0.1
    merge_topk: int = 2
    # Not in the paper: legs may only swing front-back. The joints that move the legs (animamimic/legs.py) are held
    # to rotations about the body's lateral axis, and their translations to the sagittal plane, by projecting them
    # after every optimizer step. leg_belly: where the legs start, as a fraction of the image height of the mesh.
    leg_hinge: bool = False
    leg_belly: float = 0.6


def run_stage1(seq: Sequence, cfg: Stage1Config, device, backend="auto", log_every=100, log=print):
    T, rig, mesh, cam, tr = seq.num_frames, seq.rig, seq.mesh, seq.camera, seq.tracks
    renderer = build_renderer(mesh, cam, device, backend, cfg.sigma)
    edges = torch.cat([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]).long()
    rest_len = (mesh.verts[edges[:, 0]] - mesh.verts[edges[:, 1]]).norm(dim=-1)
    keep = rest_len > 1e-6
    edges, rest_len = edges[keep], rest_len[keep]
    rest_len = rest_len.clamp_min(0.25 * rest_len.median())  # very short edges would dominate a relative measure
    if not renderer.has_rgb:
        log("[warn] This renderer has no RGB output, so L_rgb is off. Use CUDA for the full loss.")

    z_target = None
    if tr.depth is not None:
        rest = point_positions(mesh.verts[None], mesh.faces, tr.face, tr.bary)[0]
        _, z0 = cam.project(rest)
        z_target = normalize_depth_targets(tr.depth, z0, tr.visible, cfg.depth_norm, tr.ref)

    r6d, t = identity_pose(T, rig.num_joints, device)
    identity = torch.tensor(IDENTITY_6D, device=device, dtype=r6d.dtype)
    r6d.requires_grad_(True)
    t.requires_grad_(True)
    opt = torch.optim.Adam([r6d, t], lr=cfg.lr)
    non_root = torch.tensor([j for j, p in enumerate(rig.parents) if p >= 0], device=device, dtype=torch.long)
    frozen = torch.zeros(rig.num_joints, dtype=torch.bool, device=device)
    merge_order, merge_drift = [], None
    loss_merge = cfg.merge_by == "loss" and cfg.merge_at >= 0
    if cfg.merge_by not in ("motion", "loss"):
        raise ValueError(cfg.merge_by)
    merge_rounds, merging, next_merge, end = [], loss_merge, cfg.merge_at, cfg.iters
    L_ref, snapshot = None, None
    if loss_merge:
        vt = VideoTerms(renderer, mesh.faces, cam, tr, z_target, seq.mask, seq.rgb,
                        {"track": cfg.w_track, "depth": cfg.w_depth, "mask": cfg.w_mask, "rgb": cfg.w_rgb}, cfg.depth_mode)
    hinge_joints, hinge_axis = None, None
    if cfg.leg_hinge:
        groups = split_legs(mesh.verts.cpu(), mesh.faces.cpu(), cam, cfg.leg_belly)
        hinge_joints = torch.tensor(leg_joints(rig, groups), device=device, dtype=torch.long)
        hinge_axis = torch.tensor(lateral_axis(mesh.verts.cpu(), cam, groups), device=device, dtype=r6d.dtype)
        log(f"leg hinge: {len(hinge_joints)} joints {hinge_joints.tolist()}, lateral axis {hinge_axis.tolist()}")

    history = []
    it = 0
    while it < end:
        if merging and it == next_merge:
            with torch.no_grad():
                base = frame_video_loss(posed(rig, mesh.verts, r6d, t, frozen), vt)
            stop = None
            if L_ref is None:
                L_ref = float(base.mean())
                log(f"loss merge: reference video loss {L_ref:.5f} per frame at iter {it}, "
                    f"tau {cfg.merge_eps * L_ref:.6f}")
            if snapshot is not None:
                merge_rounds[-1]["loss_after_refit"] = float(base.mean())
                if float(base.mean()) > (1 + cfg.merge_eps_total) * L_ref:
                    with torch.no_grad():
                        r6d.copy_(snapshot[0])
                        t.copy_(snapshot[1])
                    frozen = snapshot[2]
                    merge_order = merge_order[:len(merge_order) - len(merge_rounds[-1]["joints"])]
                    merge_rounds[-1]["rolled_back"] = True
                    opt = torch.optim.Adam([r6d, t], lr=cfg.lr)
                    stop = f"rolled back the last round (video loss {float(base.mean()):.5f} > " \
                           f"{1 + cfg.merge_eps_total:.3f} x reference)"
            if stop is None:
                alive = [j for j, p in enumerate(rig.parents) if p >= 0 and not frozen[j]]
                if int((~frozen).sum()) <= max(cfg.merge_to, 1) or not alive:
                    stop = "joint floor reached"
                else:
                    costs = loss_merge_costs(rig, mesh.verts, r6d.detach(), t.detach(), frozen, alive, vt, base,
                                             cfg.merge_topk)
                    room = int((~frozen).sum()) - max(cfg.merge_to, 1)
                    batch = pick_batch(costs, rig.parents, cfg.merge_eps * L_ref,
                                       min(room, max(1, int(cfg.merge_batch * len(alive)))))
                    cheapest = min(costs.values())
                    if not batch:
                        stop = f"cheapest merge costs {cheapest:.6f} >= tau"
                    else:
                        snapshot = (r6d.detach().clone(), t.detach().clone(), frozen.clone())
                        frozen = frozen.clone()
                        frozen[batch] = True
                        with torch.no_grad():
                            r6d[:, frozen] = identity
                            t[:, frozen] = 0.0
                        merge_order += [(j, costs[j]) for j in batch]
                        merge_rounds.append({"iter": it, "joints": batch, "costs": [costs[j] for j in batch],
                                             "loss_before": float(base.mean()), "cheapest": cheapest,
                                             "left": int((~frozen).sum())})
                        log(f"loss merge round {len(merge_rounds)} at iter {it}: merged {len(batch)} joints, "
                            f"{int((~frozen).sum())} left, costs {min(costs[j] for j in batch):.6f}-"
                            f"{max(costs[j] for j in batch):.6f}")
                        next_merge = it + cfg.merge_refit
            if stop is not None:
                merging = False
                end = it + (cfg.iters - cfg.merge_at)
                log(f"loss merge stopped at iter {it}: {stop}; {int((~frozen).sum())} joints left, "
                    f"fitting to iter {end}")
        if not loss_merge and it == cfg.merge_at:
            frozen, merge_order, merge_drift = greedy_merge(
                rig, mesh.verts, r6d.detach(), t.detach(), frozen, cfg.merge_tol if cfg.merge_tol > 0 else float("inf"),
                keep_at_least=max(cfg.merge_to, 1), log=log)
            with torch.no_grad():
                r6d[:, frozen] = identity
                t[:, frozen] = 0.0
        A_r, A_t = forward_kinematics(rig, r6d, t)
        verts = linear_blend_skinning(rig, mesh.verts, A_r, A_t)

        xy, z = cam.project(point_positions(verts, mesh.faces, tr.face, tr.bary))
        terms = {
            "track": track_loss(xy, tr, cam.image_size),
            "smooth": smooth_loss(verts),
            "reg": pose_regularization(r6d - identity, t, cfg.rot_max, cfg.trans_max, non_root),
        }
        if cfg.w_rigid > 0:
            length = (verts[:, edges[:, 0]] - verts[:, edges[:, 1]]).norm(dim=-1)
            terms["rigid"] = ((length - rest_len) / rest_len).pow(2).mean()
        if z_target is not None:
            if cfg.depth_mode == "points":
                terms["depth"] = depth_loss(z, z_target, tr.visible)
            elif cfg.depth_mode == "mean":
                terms["depth"] = mean_depth_loss(z, z_target, tr.visible)
            else:
                raise ValueError(cfg.depth_mode)

        frames = torch.randperm(T, device=device)[:cfg.batch_frames]
        rgb_pred, mask_pred = renderer(verts[frames])
        terms["mask"] = (mask_pred - seq.mask[frames]).abs().mean()
        if rgb_pred is not None:
            terms["rgb"] = (rgb_pred - seq.rgb[frames]).abs().mean()

        loss = sum(getattr(cfg, f"w_{k}") * v for k, v in terms.items())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if hinge_joints is not None:
            project_to_hinge(r6d, t, hinge_joints, hinge_axis)
        if frozen.any():
            with torch.no_grad():  # merged joints stay at the identity
                r6d[:, frozen] = identity
                t[:, frozen] = 0.0

        if it % log_every == 0 or it == end - 1:
            row = {"iter": it, "loss": float(loss), **{k: float(v) for k, v in terms.items()}}
            history.append(row)
            log(" ".join(f"{k}={v:.5f}" if k != "iter" else f"iter={v}" for k, v in row.items()))
        it += 1

    with torch.no_grad():
        A_r, A_t = forward_kinematics(rig, r6d, t)
        verts = linear_blend_skinning(rig, mesh.verts, A_r, A_t)
    return {
        "r6d": r6d.detach(), "t": t.detach(), "A_r": A_r, "A_t": A_t,
        "verts": verts, "history": history, "config": asdict(cfg),
        "frozen": frozen.cpu(), "merge_order": [(int(j), c) for j, c in merge_order], "merge_drift": merge_drift,
        "merge_rounds": merge_rounds, "merge_ref_loss": L_ref, "iters_run": it,
        "hinge_joints": None if hinge_joints is None else hinge_joints.tolist(),
        "hinge_axis": None if hinge_axis is None else hinge_axis.tolist(),
        "hinge_max_out_of_plane_deg": None if hinge_joints is None
        else float(out_of_plane_deg(r6d.detach()[:, hinge_joints], hinge_axis).max()),
    }

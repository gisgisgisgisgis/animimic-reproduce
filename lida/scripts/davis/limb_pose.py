"""Pose every leg of a rigged animal from the video without being told which leg is which.

Instead of "near" and "far" legs, ask for every leg and frame: can its tracks be trusted?
  1 find_limbs    legs = skeleton chains (leaf up to the first branch) that reach the lowest part of the mesh
  2 check_rig     every foot of the mesh must belong to one such chain and every chain to one foot; otherwise re-rig
  3 reliability   a leg is tracked in a frame if over half of its tracks are visible, they still move like a piece of a leg
                  (no 2D stretch: turning in 3D only shortens a segment) and do not sit on the tracks of a leg in front of it
  4 fit           tracked frames: the leg follows its tracks, every segment counting the same
  5 search        other frames: try a grid of hip / knee / ankle swings, score by the video mask that nothing else explains,
                  pick the best smooth sequence (Viterbi); the tracked frames before and after pin it down
The swing axis is the body's left-right axis (from the mesh, not the camera).

  python scripts/davis/limb_pose.py --seq data/davis_bon_rhino --run outputs/davis/runs_bon/rhino/seed0 --animal rhino --out DIR
writes DIR/stage1.npz and DIR/limbs.npz (used by refine_shape.py --limbs DIR/limbs.npz); --check stops after step 3.
"""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "davis"))
from animamimic.legs import hinge_about  # noqa: E402
from animamimic.losses import point_positions, smooth_loss  # noqa: E402
from animamimic.render import RasterRenderer, render_in_chunks  # noqa: E402
from animamimic.rig import forward_kinematics, linear_blend_skinning, matrix_to_rotation_6d  # noqa: E402
from far_legs import ANKLE, HIP, KNEE, dominant_joint, splat  # noqa: E402


def find_limbs(seq, low=0.30):
    par, J, V = list(seq.rig.parents), seq.rig.joints.cpu().numpy(), seq.mesh.verts.cpu().numpy()
    y0, h = V[:, 1].min(), np.ptp(V[:, 1])
    kids = [[k for k in range(len(par)) if par[k] == j] for j in range(len(par))]
    out = []
    for leaf in range(len(par)):
        if kids[leaf]:
            continue
        c = [leaf]
        while par[c[-1]] >= 0 and len(kids[par[c[-1]]]) == 1:
            c.append(par[c[-1]])
        if len(c) >= 3 and (J[c, 1].min() - y0) / h < low:
            out.append(c[::-1])
    return out


def check_rig(seq, limbs, dom, low=0.12, min_verts=60):
    """Feet = connected pieces of the lowest 12 % of the mesh. Returns (ok, text per foot)."""
    V, dom = seq.mesh.verts.cpu().numpy(), dom.cpu().numpy()
    g = np.unique(np.round(V / 1e-5).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)
    lowv, owner = np.zeros(g.max() + 1, bool), np.full(g.max() + 1, -1)
    lowv[g[V[:, 1] < V[:, 1].min() + low * np.ptp(V[:, 1])]] = True
    for i, c in enumerate(limbs):
        owner[g[np.isin(dom, c)]] = i
    f = g[seq.mesh.faces.cpu().numpy()]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    e = e[lowv[e].all(1)]
    lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(lowv),) * 2))[1]
    text, owners = [], []
    for i in np.unique(lab[lowv]):
        o = owner[lowv & (lab == i)]
        if len(o) >= min_verts:
            share = np.bincount(o + 1, minlength=len(limbs) + 1) / len(o)
            owners.append(int(share.argmax()) - 1 if share.max() > 0.9 else -1)
            text.append(f"{len(o)} verts -> " + (f"leg {owners[-1]}" if owners[-1] >= 0 else f"NO SINGLE LEG {share.round(2).tolist()}"))
    return sorted(owners) == list(range(len(limbs))), text


def reliability(seq, limbs, dom, min_seg=6, max_stretch=1.5, max_resid=0.35):
    """(L, T) bool, and the (L, N) track membership. Uses only the tracks."""
    tr = seq.tracks
    tj = dom[seq.mesh.faces[tr.face][:, 0]].cpu().numpy()
    xy, vis, ref = tr.xy.cpu().numpy(), tr.visible.cpu().numpy(), tr.ref
    z = seq.camera.project(seq.rig.joints[None].float())[1].reshape(-1).cpu().numpy()
    T = len(xy)
    on = np.stack([np.isin(tj, c[1:]) for c in limbs])
    ok, why = np.zeros((len(limbs), T), bool), [[""] * T for _ in limbs]
    body = ~np.isin(tj, sum(limbs, []))

    def affine(sel, k):
        a = np.c_[xy[ref, sel], np.ones(sel.sum())]
        m = np.linalg.lstsq(a, xy[k, sel], rcond=None)[0]
        return m[:2], np.median(np.linalg.norm(a @ m - xy[k, sel], axis=1))
    for k in range(T):
        zoom = np.linalg.svd(affine(body & vis[k] & vis[ref], k)[0])[1].max()
        for i, c in enumerate(limbs):
            n0, now = (on[i] & vis[ref]).sum(), on[i] & vis[k] & vis[ref]
            if now.sum() < max(0.5 * n0, min_seg):
                why[i][k] = "-"  # lost
                continue
            good = bad = 0
            for j in c[1:]:
                s = now & (tj == j)
                if s.sum() < min_seg:
                    continue
                A, r = affine(s, k)
                fine = np.linalg.svd(A)[1].max() < max_stretch * zoom and r < max_resid * xy[ref, s].std(0).max()
                good, bad = good + fine * s.sum(), bad + (not fine) * s.sum()
            if bad > good:
                why[i][k] = "s"  # smeared
                continue
            front = np.zeros(T > 0 and len(tj), bool)
            for j, c2 in enumerate(limbs):
                if j != i and z[c2].mean() < z[c].mean():
                    front |= on[j] & vis[k]
            if front.any():
                d = np.linalg.norm(xy[k, now][:, None] - xy[k, front][None], axis=-1).min(1)
                if (d < 4).mean() > 0.5:
                    why[i][k] = "o"  # on top of a nearer leg
                    continue
            ok[i, k], why[i][k] = True, "#"
        # runs shorter than 3 frames are not evidence
    for i in range(len(limbs)):
        k = 0
        while k < T:
            e = k
            while e < T and ok[i, e] == ok[i, k]:
                e += 1
            if ok[i, k] and e - k < 3 and not k <= ref < e:
                ok[i, k:e] = False
                why[i][k:e] = ["r"] * (e - k)
            k = e
    return ok, on, ["".join(w) for w in why]


def lateral(verts):
    """Horizontal direction across the body: the minor axis of the vertices seen from above."""
    p = verts[:, [0, 2]] - verts[:, [0, 2]].mean(0)
    a = torch.linalg.eigh(p.T @ p)[1][:, 0]
    return torch.stack([a[0], torch.zeros_like(a[0]), a[1]])


@torch.no_grad()
def blend_edges(rig, rest, faces, chain, n_max=6000):
    """Edges where the leg's skin fades into the body (some vertex with 2-98% of its weight on the leg): (E, 2) and the
    rest lengths. These tear first when the leg swings."""
    wc = (rig.skin_w * torch.isin(rig.skin_idx, torch.tensor(chain, device=rest.device))).sum(1)
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    mid = (wc > 0.02) & (wc < 0.98)
    e = e[mid[e].any(1)]
    if len(e) > n_max:
        e = e[torch.randperm(len(e), generator=torch.Generator().manual_seed(0))[:n_max].to(e.device)]
    return e, (rest[e[:, 0]] - rest[e[:, 1]]).norm(dim=-1).clamp_min(1e-6)


def search(seq, rest, r6d, t, chain, hidden, ok, on, care, axis, motion=0.04, scale=2, w_stretch=0.0):
    """Swing angles (T, 3) of one leg. `hidden`: joints of legs that are not placed yet (left out of the picture).
    w_stretch: penalty on the leg-to-body blend edges stretched beyond 10% (mean excess strain), against mask pixels."""
    rig, cam, mesh, tr, dev = seq.rig, seq.camera, seq.mesh, seq.tracks, r6d.device
    n, T, dom = cam.image_size, len(r6d), dominant_joint(rig)
    combos = torch.tensor(list(itertools.product(HIP, KNEE, ANKLE)), dtype=torch.float32, device=dev)
    rot = matrix_to_rotation_6d(hinge_about(axis, combos * math.pi / 180))
    eye = matrix_to_rotation_6d(torch.eye(3, device=dev))
    V = linear_blend_skinning(rig, rest, *forward_kinematics(rig, r6d, t))
    off = torch.isin(dom, torch.tensor(hidden, device=dev))
    keep = mesh.faces[~off[mesh.faces].all(1)]
    body = render_in_chunks(RasterRenderer(type(mesh)(mesh.verts, keep, mesh.uv, mesh.texture), cam, dev, sigma=1e-6), V)[1]
    half = lambda x: F.avg_pool2d(x.float()[:, None], scale)[:, 0] > 0.5  # noqa: E731
    body, mask, sure = half(body > 0.5), half(seq.mask > 0.5), half(care)
    near_body = F.max_pool2d(body.float()[:, None], 5, 1, 2)[:, 0] > 0.5
    want, bad = (mask & ~near_body).float(), (~mask & ~body & sure).float()
    sel = torch.isin(dom, torch.tensor(chain, device=dev))
    sub = type(rig)(rig.joints, rig.parents, rig.skin_idx[sel], rig.skin_w[sel])
    score = torch.zeros(T, len(combos), device=dev)
    if w_stretch > 0:
        be, bl0 = blend_edges(rig, rest, mesh.faces, chain)
        bv, binv = torch.unique(be, return_inverse=True)
        bsub = type(rig)(rig.joints, rig.parents, rig.skin_idx[bv], rig.skin_w[bv])
    for k in range(T):
        v = tr.visible[k] & on
        f = mesh.faces[tr.face[v]].reshape(-1)
        ts = type(rig)(rig.joints, rig.parents, rig.skin_idx[f], rig.skin_w[f])
        for s in range(0, len(combos), 128):
            c = rot[s:s + 128]
            q, tt = r6d[k][None].repeat(len(c), 1, 1), t[k][None].repeat(len(c), 1, 1)
            q[:, chain[:3]], q[:, chain[3:]], tt[:, chain] = c, eye, 0.0
            A = forward_kinematics(rig, q, tt)
            leg = splat(cam.project(linear_blend_skinning(sub, rest[sel], *A))[0], n, scale)
            score[k, s:s + 128] = (leg * want[k]).sum((1, 2)) - (leg * bad[k]).sum((1, 2))
            if w_stretch > 0:
                pb = linear_blend_skinning(bsub, rest[bv], *A)[:, binv]  # (C, E, 2, 3)
                strain = ((pb[:, :, 0] - pb[:, :, 1]).norm(dim=-1) / bl0 - 1).abs()
                score[k, s:s + 128] -= w_stretch * (strain - 0.1).clamp_min(0).mean(1)
            if ok[k] and v.sum() >= 5:
                p = linear_blend_skinning(ts, rest[f], *A).view(len(c), -1, 3, 3)
                p = cam.project((p * tr.bary[v][None, ..., None]).sum(2))[0]
                score[k, s:s + 128] -= 30 * (p - tr.xy[k, v]).norm(dim=-1).mean(1)
    score = score - 1.5e-4 * combos[:, 1:].pow(2).sum(1)
    step = motion * (combos[:, None] - combos[None]).pow(2).sum(-1)
    best, back = score[0], []
    for k in range(1, T):
        m, i = (best[None] - step).max(1)
        back.append(i)
        best = m + score[k]
    path = [int(best.argmax())]
    for i in reversed(back):
        path.append(int(i[path[-1]]))
    a = combos[path[::-1]]
    return F.avg_pool1d(F.pad(a.T[None], (1, 1), mode="replicate"), 3, 1)[0].T


def segment_track(xy, tr, segments, n):
    """Mean track error in which every leg segment counts the same, however few tracks it has."""
    d = (xy - tr.xy).norm(dim=-1) / n * tr.visible
    return sum(d[:, s].sum() / tr.visible[:, s].sum().clamp_min(1) for s in segments) / len(segments)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--run")
    ap.add_argument("--animal", default="")
    ap.add_argument("--occluder", choices=["hand", "none"], default="hand")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--w_stretch", type=float, default=0.0, help="search: penalty on torn leg-to-body skin (try 3000)")
    args = ap.parse_args()
    from animamimic.sequence import load_sequence
    from refine_shape import occluder
    dev = torch.device("cpu" if args.check else "cuda")
    seq = load_sequence(args.seq, dev, 384, 0 if args.check else 30)
    rig, mesh, cam, tr, n = seq.rig, seq.mesh, seq.camera, seq.tracks, seq.camera.image_size
    dom, limbs = dominant_joint(rig), find_limbs(seq)
    from rig_check import validate
    strict = validate(seq)
    rig_ok, feet = strict["ok"], strict["feet"]
    ok, on, why = reliability(seq, limbs, dom)
    print(f"{args.seq}: {len(limbs)} legs, rig {'OK' if rig_ok else 'NOT OK: ' + '; '.join(strict['why'])}; feet: " + "; ".join(feet))
    for i, c in enumerate(limbs):
        print(f"  leg {i} joints {c} tracks {int(on[i].sum()):4d}  frames {why[i]}", flush=True)
    if args.check:
        return
    s1 = dict(np.load(Path(args.run) / "stage1.npz"))
    r6d, t = torch.from_numpy(s1["r6d"]).to(dev), torch.from_numpy(s1["t"]).to(dev)
    T = len(r6d)
    care = torch.ones_like(seq.mask, dtype=torch.bool)
    if args.occluder == "hand":
        care = ~(torch.from_numpy(occluder(args.animal, T, n)).to(dev) & (seq.mask < 0.5))
    ok_t, on_t = torch.from_numpy(ok).to(dev), torch.from_numpy(on).to(dev)
    for i in range(len(limbs)):
        tr.visible[:, on_t[i]] &= ok_t[i][:, None]
    tj = dom[mesh.faces[tr.face][:, 0]]
    joints = torch.tensor(sum(limbs, []), device=dev)
    segments = [s for s in (tj == j for j in joints) if s.sum() >= 5]

    def fit(r6d, movable, hold, iters, lr):
        """Legs onto their tracks: rotations where `movable` (T, J) only; pulled to the start where `hold` (T, J)."""
        x, start = r6d.clone().requires_grad_(True), r6d.clone()
        opt = torch.optim.Adam([x], lr=lr)
        for it in range(iters):
            V = linear_blend_skinning(rig, mesh.verts, *forward_kinematics(rig, x, t))
            e = segment_track(cam.project(point_positions(V, mesh.faces, tr.face, tr.bary))[0], tr, segments, n)
            loss = 30 * e + 10 * smooth_loss(V) + 10 * ((x - start).pow(2).sum(-1) * hold).mean()
            opt.zero_grad()
            loss.backward()
            x.grad *= movable[..., None]
            opt.step()
        print(f"  fit: mean track error per segment {float(e) * n:.2f} px", flush=True)
        return x.detach()

    movable = torch.zeros(T, rig.num_joints, device=dev)
    hold = torch.zeros_like(movable)
    for c in limbs:
        movable[:, c] = 1
    r6d = fit(r6d, movable, hold, 500, 5e-3)
    axis = lateral(mesh.verts)
    print("  angle between body lateral axis and camera axis: %.0f deg" % math.degrees(math.acos(min(1, abs(float(axis @ cam.R[:, 2]))))))
    todo = sorted((i for i in range(len(limbs)) if not ok[i].all()), key=lambda i: -ok[i].sum())
    eye = matrix_to_rotation_6d(torch.eye(3, device=dev))
    for m, i in enumerate(todo):  # best-tracked first; a placed leg is part of the picture for the next one
        c = limbs[i]
        a = search(seq, mesh.verts, r6d, t, c, sum((limbs[j] for j in todo[m:]), []), ok[i], on_t[i], care, axis,
                   w_stretch=args.w_stretch)
        r6d[:, c[:3]], r6d[:, c[3:]], t[:, c] = matrix_to_rotation_6d(hinge_about(axis, a * math.pi / 180)), eye, 0.0
        hold[:, c] = (~ok_t[i]).float()[:, None]
        print(f"  searched leg {i}: hip {a[:, 0].round().int().tolist()}", flush=True)
    if todo:
        r6d = fit(r6d, movable, hold, 200, 2e-3)
    V = linear_blend_skinning(rig, mesh.verts, *forward_kinematics(rig, r6d, t))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "stage1.npz", r6d=r6d.cpu().numpy(), t=t.cpu().numpy(), verts=V.cpu().numpy(), frozen=s1["frozen"])
    leg = np.full(rig.num_joints, -1)
    for i, c in enumerate(limbs):
        leg[c] = i
    np.savez(out / "limbs.npz", leg_of_joint=leg, ok=ok, visible=tr.visible.cpu().numpy())
    json.dump({"limbs": limbs, "rig_ok": rig_ok, "feet": feet, "frames": why}, open(out / "limbs.json", "w"), indent=1)


if __name__ == "__main__":
    main()

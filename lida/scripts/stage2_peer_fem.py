"""Stage 2 with the group repo's FEM (`src/animimic/fem.py`) on this repo's Stage 1 results.

The group repo (github.com/gisgisgisgisgis/animimic-reproduce, branch fix/joint-temporal-stability) is cloned
read-only into third_party/animimic-peer (or, inside that repo's lida/ folder, found one level up); its fem.py is
imported as is. This script rebuilds that repo's
physics inputs the way its `physics.tetrahedralize` does (pinned nodes, owners, embedding, joint groups) from
our tet mesh and rig, drives the pinned nodes with our Stage 1 skinning transforms, and either
  --check K       simulates the first K frames with both engines from the same state and reports the gap, or
  (default)       fits Young's modulus like its `physics.fit_material`: two levels, Adam on log E with
                  gradient-norm clipping 1, the same cluster split, and our Stage 2 losses for supervision.
Defaults are that repo's physics settings: E0 1e4, density 1, Poisson 0.45 (fixed in its code), 4 substeps.

  .venv/bin/python scripts/stage2_peer_fem.py --seq data/paper_cat --stage1 outputs/paper_cat_sharp_rigid/stage1.npz \
      --out outputs/paper_cat_sharp_rigid/stage2_peer --fps 6.2 --iters 10 10
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animamimic.fem import TetFEM, lame  # noqa: E402
from animamimic.losses import depth_loss, normalize_depth_targets, point_positions, smooth_loss, track_loss  # noqa: E402
from animamimic.render import build_renderer  # noqa: E402
from animamimic.rig import forward_kinematics  # noqa: E402
from animamimic.sequence import load_sequence  # noqa: E402

PEER = ROOT / "third_party/animimic-peer/src/animimic/fem.py"
if not PEER.exists():  # running from the group repo's lida/ folder
    PEER = ROOT.parent / "src/animimic/fem.py"


def load_peer_fem():
    spec = importlib.util.spec_from_file_location("peer_fem", PEER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BACKEND.set("torch")  # the Warp backend only evaluates the same energy faster on CUDA
    return module


def peer_inputs(tet_verts, tets, surface, joints, weights_dense):
    """physics.tetrahedralize after fTetWild: orientation, embedding, pinned nodes and owners, groups."""
    points, tets = np.asarray(tet_verts, np.float64), np.asarray(tets, np.int64).copy()
    p = points[tets]
    det = np.linalg.det(np.stack((p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]), -1))
    tets[det < 0] = tets[det < 0][:, [1, 0, 2, 3]]
    centers = points[tets].mean(1)
    tree = cKDTree(centers)
    _, cand = tree.query(surface, k=min(32, len(tets)))
    tetra = points[tets[cand]]                                   # (S, 32, 4, 3)
    mats = np.stack((tetra[..., 1, :] - tetra[..., 0, :], tetra[..., 2, :] - tetra[..., 0, :],
                     tetra[..., 3, :] - tetra[..., 0, :]), -1)
    tail = np.linalg.solve(mats, (surface[:, None] - tetra[..., 0, :])[..., None])[..., 0]
    bary = np.concatenate((1 - tail.sum(-1, keepdims=True), tail), -1)
    pick = np.maximum(-bary, 0).sum(-1).argmin(1)             # least negative extrapolation
    rows = np.arange(len(surface))
    chosen, beta = cand[rows, pick], bary[rows, pick]
    nearest = tree.query(joints)[1]
    fixed = np.zeros(len(points), bool)
    owner = np.full(len(points), -1)
    for j, t in enumerate(nearest):
        if weights_dense[:, j].sum() <= 0:
            continue
        for v in tets[t]:
            old = owner[v]
            if old < 0 or np.linalg.norm(points[v] - joints[j]) < np.linalg.norm(points[v] - joints[old]):
                owner[v] = j
                fixed[v] = True
    groups = cKDTree(joints).query(centers)[1]
    return points, tets, chosen, beta, fixed, owner, groups


def split_groups(groups, centers):
    """physics.fit_material's second level: halve every group at the median of its widest axis."""
    new = groups * 2
    for g in groups.unique():
        sel = groups == g
        axis = centers[sel].var(0, unbiased=False).argmax()
        new[sel] += (centers[sel, axis] > centers[sel, axis].median()).long()
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--out", required=True, help="output prefix; writes <out>.npz and <out>.json")
    ap.add_argument("--fps", type=float, required=True, help="(frames - 1) / clip seconds, 6.2 for the paper videos")
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--E", type=float, default=1e4)
    ap.add_argument("--density", type=float, default=1.0)
    ap.add_argument("--iters", type=int, nargs=2, default=[10, 10], help="coarse and fine iterations; 0 0 = simulate once")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--sigma", type=float, default=1e-5)
    ap.add_argument("--skin_smooth", type=int, default=30)
    ap.add_argument("--check", type=int, default=0, help="only compare both engines over this many frames")
    ap.add_argument("--tet", default="tet.npz", help="tet mesh in the sequence folder; tet_peer.npz is the group repo's cut")
    args = ap.parse_args()

    torch.manual_seed(0)
    peer = load_peer_fem()
    dev = torch.device("cpu")
    seq = load_sequence(args.seq, dev, args.image_size, args.skin_smooth)
    tet = np.load(Path(args.seq) / args.tet)
    surface = seq.mesh.verts.numpy().astype(np.float64)
    joints = seq.rig.joints.numpy().astype(np.float64)
    dense = np.zeros((len(surface), seq.rig.num_joints))
    np.add.at(dense, (np.arange(len(surface))[:, None].repeat(4, 1), seq.rig.skin_idx.numpy()), seq.rig.skin_w.numpy())
    points, tets_np, chosen, beta, fixed_np, owner_np, groups_np = peer_inputs(tet["verts"], tet["tets"], surface, joints, dense)

    s1 = np.load(args.stage1)
    A_r, A_t = forward_kinematics(seq.rig, torch.from_numpy(s1["r6d"]), torch.from_numpy(s1["t"]))
    A_r, A_t = A_r.double(), A_t.double()
    rest = torch.from_numpy(points)
    tets = torch.from_numpy(tets_np)
    fixed = torch.from_numpy(fixed_np)
    owner = torch.from_numpy(owner_np.clip(0))
    groups = torch.from_numpy(groups_np)
    embedding = tets[torch.from_numpy(chosen)]
    bary = torch.from_numpy(beta)
    targets = (A_r[:, owner] @ rest[None, :, :, None])[..., 0] + A_t[:, owner]          # (T, N, 3)
    mass = torch.zeros(len(rest), dtype=torch.float64).index_add_(
        0, tets.flatten(), (peer.volumes(rest, tets).abs()[:, None].expand(-1, 4) / 4).flatten()) * args.density
    dt = 1.0 / args.fps
    h = dt / args.substeps
    T = len(targets)
    info = {"tet_nodes": len(rest), "tets": len(tets), "pinned": int(fixed.sum()), "groups": int(groups.max()) + 1,
            "dt": dt, "substeps": args.substeps, "E0": args.E, "density": args.density, "poisson": 0.45}
    print(json.dumps(info), flush=True)

    def simulate(log_e, frames, notify=None):
        x, v = peer.initial_state(rest, tets, mass, log_e, h, fixed, targets[0], 8, notify)
        states = [x]
        for f in range(1, frames):
            for s in range(args.substeps):
                boundary = targets[f - 1].lerp(targets[f], (s + 1) / args.substeps)
                x, v = peer.adaptive_step(rest, tets, mass, x, v, log_e, h, fixed, boundary, 8, notify)
            states.append(x)
        return torch.stack(states)

    if args.check:
        K = args.check
        log_e = torch.full((len(tets),), float(np.log(args.E)), dtype=torch.float64)
        t0 = time.time()
        with torch.no_grad():
            theirs = simulate(log_e, K)
        t_peer = time.time() - t0
        ours_fem = TetFEM(points, tets_np, args.density, 0.45, "cpu")  # same orientation, nu 0.45 like theirs
        pinned = torch.where(fixed)[0]
        traj = torch.cat([targets[f - 1:f, pinned].lerp(targets[f:f + 1, pinned], s / args.substeps)
                          for f in range(1, K) for s in range(args.substeps)] + [targets[K - 1:K, pinned]])
        t0 = time.time()
        ours = ours_fem.simulate(theirs[0].clone(), torch.zeros_like(rest), log_e.exp(), pinned, traj, h,
                                 tol=1e-10, cg_iters=2000)[:: args.substeps]
        t_ours = time.time() - t0
        gap = (ours - theirs).norm(dim=-1)
        size = float((rest.max(0).values - rest.min(0).values).max())
        motion = (theirs - theirs[:1]).norm(dim=-1)
        report = {"frames": K, "seconds_peer": round(t_peer, 1), "seconds_ours": round(t_ours, 1),
                  "max_gap_pct_size": round(float(gap.max()) / size * 100, 5),
                  "mean_gap_pct_size": round(float(gap.mean()) / size * 100, 6),
                  "mean_motion_pct_size": round(float(motion.mean()) / size * 100, 4),
                  "per_frame_max_gap_pct": [round(float(g) / size * 100, 5) for g in gap.max(1).values]}
        print(json.dumps(report, indent=1))
        json.dump({**info, **report}, open(f"{args.out}_check.json", "w"), indent=1)
        return

    renderer = build_renderer(seq.mesh, seq.camera, dev, "raster", args.sigma)
    tr, cam = seq.tracks, seq.camera
    rest_pts = point_positions(seq.mesh.verts[None], seq.mesh.faces, tr.face, tr.bary)[0]
    z_target = normalize_depth_targets(tr.depth, cam.project(rest_pts)[1], tr.visible, "per_frame")
    weights = {"track": 10.0, "smooth": 10.0, "depth": 1.0, "mask": 1.0, "rgb": 1.0}

    def surface_of(traj):
        return (traj[:, embedding] * bary[None, ..., None]).sum(-2).float()

    history, centers = [], rest[tets].mean(1)
    log_e = None
    t_start = time.time()
    traj = None
    for level, iters in enumerate(args.iters):
        if level:
            old = log_e.detach()
            groups = split_groups(groups, centers)
            init = old[torch.arange(int(groups.max()) + 1) // 2]
        else:
            init = torch.full((int(groups.max()) + 1,), float(np.log(args.E)), dtype=torch.float64)
        log_e = init.clone().requires_grad_()
        opt = torch.optim.Adam([log_e], lr=args.lr)
        for it in range(iters):
            t0 = time.time()
            opt.zero_grad()
            traj = simulate(log_e[groups], T)
            verts = surface_of(traj)
            xy, z = cam.project(point_positions(verts, seq.mesh.faces, tr.face, tr.bary))
            terms = {"track": track_loss(xy, tr, cam.image_size), "smooth": smooth_loss(verts),
                     "depth": depth_loss(z, z_target, tr.visible)}
            pick = torch.randperm(T)[:4]
            rgb, mask = renderer(verts[pick])
            terms["mask"] = (mask - seq.mask[pick]).abs().mean()
            terms["rgb"] = (rgb - seq.rgb[pick]).abs().mean()
            loss = sum(weights[k] * v for k, v in terms.items())
            loss.backward()
            torch.nn.utils.clip_grad_norm_([log_e], 1.0)
            opt.step()
            row = {"level": level, "iter": it, "loss": float(loss), **{k: float(v) for k, v in terms.items()},
                   "seconds": round(time.time() - t0, 1),
                   "E_rel_range_pct": [round(float((log_e.detach().exp() / args.E - 1).min() * 100), 3),
                                       round(float((log_e.detach().exp() / args.E - 1).max() * 100), 3)]}
            history.append(row)
            print(json.dumps(row), flush=True)
            json.dump({**info, "history": history}, open(f"{args.out}.json", "w"), indent=1)
    with torch.no_grad():
        final_log_e = (log_e.detach() if log_e is not None else torch.full((int(groups.max()) + 1,), float(np.log(args.E)),
                                                                            dtype=torch.float64))[groups]
        traj = simulate(final_log_e, T)
        verts = surface_of(traj)
    np.savez(f"{args.out}.npz", verts=verts.numpy(), tet_x=traj.float().numpy(), log_e=final_log_e.numpy(),
             groups=groups.numpy())
    json.dump({**info, "history": history, "seconds_total": round(time.time() - t_start, 1)}, open(f"{args.out}.json", "w"),
              indent=1)
    print(f"wrote {args.out}.npz; {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()

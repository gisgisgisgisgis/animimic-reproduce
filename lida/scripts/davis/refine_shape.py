"""Refine the rest mesh with the whole clip: one shape offset shared by all 32 frames, optimized with the poses.

Starts from a finished Stage 1 run. Stage 1 explains each frame's pose, so every frame constrains the same rest shape (no
averaging over poses). Same losses as Stage 1, plus
  cover   pixels of the video mask the mesh does not cover pull the nearest projected surface point (hidden ones too):
          the rasterized mask has no gradient more than a few pixels away, so a leg that stayed behind never got back
  shape   the offset is u smoothed by (I + lambda L)^-1 (so it bends the surface, not single vertices), kept small (w_dv)
          and edge lengths of the new rest mesh stay near the original ones (w_iso)
Pixels outside the video mask where something stands in front of the animal (OCCLUDER) are ignored by mask and rgb.

Check without circularity: --holdout frames are used for the poses only, their losses do not reach the shape.
--no_shape is the control: same steps and losses, poses only.

  python scripts/davis/refine_shape.py --seq data/davis_bon_rhino --run outputs/davis/runs_bon/rhino/seed0 --animal rhino \
      --out_seq data/davis_ref_rhino --out outputs/davis/runs_ref/rhino/seed0
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from PIL import Image
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.losses import depth_loss, normalize_depth_targets, point_positions, pose_regularization, smooth_loss, track_loss  # noqa: E402
from animamimic.render import RasterRenderer, render_in_chunks  # noqa: E402
from animamimic.rig import IDENTITY_6D, forward_kinematics, linear_blend_skinning  # noqa: E402
from animamimic.sequence import load_sequence  # noqa: E402


def occluder(animal, T, n):
    """(T, n, n) bool, marked by eye on the uncropped frames (384 px units). Rhino: the tree on the left, whose right
    edge moves from x = 20 to 78, and the rock pile in front of the front feet. Other clips: nothing."""
    occ = np.zeros((T, n, n), bool)
    if animal == "rhino":
        y, x = np.mgrid[:n, :n] * 384.0 / n
        for t in range(T):
            edge = np.interp(t, [0, 6, 12, 16, 20, 24, 28, 31], [20, 31, 41, 49, 57, 65, 73, 78])
            occ[t] = (x < edge + 2) | ((y > 228) & (x < 225 + 33 * t / 31))
    return occ


class Smooth(torch.autograd.Function):
    """x = A^-1 u with A symmetric; the backward pass is the same solve."""
    solve = None

    @staticmethod
    def forward(ctx, u):
        return torch.from_numpy(Smooth.solve(u.detach().cpu().double().numpy())).to(u)

    @staticmethod
    def backward(ctx, g):
        return torch.from_numpy(Smooth.solve(g.cpu().double().numpy())).to(g)


def write_seq(src, dst, rest, camera_size):
    """Copy of the sequence whose rigged.glb has the new rest positions. The loader centers and scales the mesh, so the
    camera moves into the new frame too. Returns (center, scale) for the posed vertices and the joint translations."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("frames", "masks", "rgba"):
        shutil.copytree(src / f, dst / f, dirs_exist_ok=True)
    for f in ("tracks.npz", "depth.npz", "davis_crop.json", "frame0.png", "frame0_mask.png", "frame0_rgba.png", "input_video.mp4",
              "pick.json", "reference_mask.png"):
        if (src / f).exists():
            shutil.copy(src / f, dst / f)
    glb = RiggedGLB(src / "rigged.glb")
    prims = [p for n in glb.g.nodes if n.skin == 0 and n.mesh is not None for p in glb.g.meshes[n.mesh].primitives]
    assert len(prims) == 1
    raw = (rest / glb.scale + glb.center).astype(np.float32)
    a = glb.g.accessors[prims[0].attributes.POSITION]
    bv = glb.g.bufferViews[a.bufferView]
    assert a.componentType == 5126 and bv.byteStride in (None, 12) and a.count == len(raw)
    start = (bv.byteOffset or 0) + (a.byteOffset or 0)
    blob = bytearray(glb.blob)
    blob[start:start + raw.nbytes] = raw.tobytes()
    a.min, a.max = raw.min(0).tolist(), raw.max(0).tolist()
    glb.g.set_binary_blob(bytes(blob))
    glb.g.save_binary(str(dst / "rigged.glb"))
    c, s = (rest.min(0) + rest.max(0)) / 2, 1.0 / float((rest.max(0) - rest.min(0)).max())
    cam = Camera.from_json(src / "camera.json")
    Camera(cam.R, (torch.from_numpy(c).float() @ cam.R + cam.T) * s, cam.fov_deg, camera_size).to_json(dst / "camera.json")
    return c, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--run", required=True, help="folder with the stage1.npz to start from")
    ap.add_argument("--animal", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out_seq", default=None, help="write the sequence with the refined rest mesh here")
    ap.add_argument("--no_shape", action="store_true")
    ap.add_argument("--holdout", type=int, nargs="*", default=[8, 9, 10, 11, 20, 21, 22, 23, 28, 29, 30, 31])
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr_pose", type=float, default=2e-3)
    ap.add_argument("--lr_shape", type=float, default=1e-3)
    ap.add_argument("--smooth_lambda", type=float, default=30.0)
    ap.add_argument("--safe_shape", action="store_true",
                    help="only the silhouette (plus the shape terms) moves the shape, and the lower legs keep theirs. Without "
                         "it color, tracks and cover also dent the skin and bend the feet of legs whose pose is wrong")
    ap.add_argument("--legs", action="store_true",
                    help="keep the near legs on their own tracks, search where the far legs are once they pass behind them "
                         "(far_legs.py), and never let cover pull a near leg")
    ap.add_argument("--limbs", default=None, help="limbs.npz of limb_pose.py (then --run is its folder): like --legs, but which "
                    "leg is held by its tracks and which by the searched pose is decided per leg and frame")
    ap.add_argument("--occluder", choices=["hand", "none"], default="hand")
    ap.add_argument("--w_cover", type=float, default=2.0)
    ap.add_argument("--w_dv", type=float, default=1.0)
    ap.add_argument("--w_iso", type=float, default=1.0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev, src, out = torch.device("cuda"), Path(args.seq), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seq = load_sequence(src, dev, 384, 30)
    T, rig, mesh, cam, tr, n = seq.num_frames, seq.rig, seq.mesh, seq.camera, seq.tracks, seq.camera.image_size
    s1 = np.load(Path(args.run) / "stage1.npz")
    r6d = torch.from_numpy(s1["r6d"]).to(dev).requires_grad_(True)
    t = torch.from_numpy(s1["t"]).to(dev).requires_grad_(True)

    # welded vertices, edges and the smoothing operator
    _, first, group = np.unique(np.round(mesh.verts.cpu().numpy() / 1e-5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    group = group.reshape(-1)
    F = group[mesh.faces.cpu().numpy()]
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    N = len(first)
    W = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(N, N)).tocsr()
    L = sp.diags(np.asarray(W.sum(1)).ravel()) - W
    Smooth.solve = splu((sp.identity(N) + args.smooth_lambda * L).tocsc()).solve
    P0, G, E = mesh.verts[torch.from_numpy(first).to(dev)], torch.from_numpy(group).to(dev), torch.from_numpy(e).to(dev)
    len0 = (P0[E[:, 0]] - P0[E[:, 1]]).norm(dim=-1)
    len0c = len0.clamp_min(0.25 * len0.median())
    vfirst = torch.from_numpy(first).to(dev)
    u = torch.zeros_like(P0, requires_grad=True)
    h = (P0[:, 1] - P0[:, 1].min()) / (P0[:, 1].max() - P0[:, 1].min())
    h = ((h - 0.25) / 0.20).clamp(0, 1) if args.safe_shape else torch.ones_like(h)
    free = (h * h * (3 - 2 * h))[:, None]  # 0 below 25 % of the height (lower legs), 1 above 45 %
    offset = lambda: free * Smooth.apply(u) if not args.no_shape else torch.zeros_like(P0)  # noqa: E731

    renderer = RasterRenderer(mesh, cam, dev, sigma=1e-5)
    care = ~(torch.from_numpy(occluder(args.animal if args.occluder == "hand" else "", T, n)).to(dev) & (seq.mask < 0.5))
    hold = torch.zeros(T, dtype=torch.bool, device=dev)
    hold[args.holdout] = True
    if args.legs:
        from far_legs import FAR_LEGS, NEAR_LEGS, dominant_joint, lose_tracks, search
        dom = dominant_joint(rig)
        far, near = FAR_LEGS[args.animal], NEAR_LEGS[args.animal]
        far_j, near_j = (torch.tensor(sum(x.values(), []), device=dev) for x in (far, near))
        for name, chain in far.items():
            print(name, "far-leg tracks, dropped from frame:", lose_tracks(tr, mesh.faces, dom, chain, tr.ref))
        tj = dom[mesh.faces[tr.face][:, 0]]
        near_sets = [s for s in (tj == j for j in near_j) if s.sum() >= 5]
        near_v = torch.isin(dom[vfirst], near_j)
        follow_v, wall_v = near_v.expand(T, -1), torch.isin(dom[vfirst], far_j).expand(T, -1)
        leg_j = torch.cat([near_j, far_j])
    if args.limbs:
        from far_legs import dominant_joint
        dom, lz = dominant_joint(rig), np.load(args.limbs)
        leg, ok = torch.from_numpy(lz["leg_of_joint"]).to(dev), torch.from_numpy(lz["ok"]).to(dev)  # (J,), (legs, T)
        tj = dom[mesh.faces[tr.face][:, 0]]
        for i in range(len(ok)):
            tr.visible[:, leg[tj] == i] &= ok[i][:, None]
        leg_j = torch.nonzero(leg >= 0)[:, 0]
        near_sets = [s for s in (tj == j for j in leg_j) if s.sum() >= 5]
        vl = leg[dom[vfirst]]
        follow_v = (vl >= 0) & ok.T[:, vl.clamp_min(0)]  # (T, N) on a leg that has tracks in this frame
        wall_v = (vl >= 0) & ~follow_v
    if args.legs or args.limbs:
        def near_track(xy):  # every leg segment counts the same, however few tracks it has
            d = (xy - tr.xy).norm(dim=-1) / n * tr.visible
            return sum(d[:, s].sum() / tr.visible[:, s].sum().clamp_min(1) for s in near_sets) / len(near_sets)
    rest0 = point_positions(mesh.verts[None], mesh.faces, tr.face, tr.bary)[0]
    z_target = normalize_depth_targets(tr.depth, cam.project(rest0)[1], tr.visible, "per_frame", tr.ref)
    identity = torch.tensor(IDENTITY_6D, device=dev)
    non_root = torch.tensor([j for j, p in enumerate(rig.parents) if p >= 0], device=dev)
    reg_j = torch.ones(rig.num_joints, 1, device=dev)
    if args.legs or args.limbs:  # a walking leg is far from its rest rotation
        reg_j[leg_j] = 0.0
    opt = torch.optim.Adam([{"params": [r6d, t], "lr": args.lr_pose}] + ([] if args.no_shape else [{"params": [u], "lr": args.lr_shape}]))
    mask_px = [torch.nonzero(seq.mask[k] > 0.5) for k in range(T)]

    def posed(dv):
        rest = (P0 + dv)[G]
        A_r, A_t = forward_kinematics(rig, r6d, t)
        v = linear_blend_skinning(rig, rest, A_r, A_t)
        if not args.no_shape and hold.any():  # held-out frames move the poses, never the shape
            v = torch.where(hold[:, None, None], linear_blend_skinning(rig, rest.detach(), A_r, A_t), v)
        return v

    if args.legs:
        o = torch.optim.Adam([r6d], lr=5e-3)
        for it in range(500):  # near legs back onto their tracks: rotations only, no image losses
            V = posed(torch.zeros_like(P0))
            loss = 30 * near_track(cam.project(point_positions(V, mesh.faces, tr.face, tr.bary))[0]) + 10 * smooth_loss(V)
            o.zero_grad()
            loss.backward()
            g = torch.zeros_like(r6d)
            g[:, near_j] = r6d.grad[:, near_j]
            r6d.grad = g
            o.step()
            if it % 100 == 0 or it == 499:
                print(f"near legs iter={it} loss={float(loss):.5f}", flush=True)
        with torch.no_grad():
            r6d.copy_(search(seq, mesh.verts, r6d, t, far, care)[0])
            t[:, far_j] = 0.0
    if args.legs or args.limbs:
        with torch.no_grad():
            V = posed(torch.zeros_like(P0))
            far0 = V[:, vfirst]
            leg_v = (follow_v | wall_v).any(0)
            leg_z0 = cam.project(V[:, vfirst][:, leg_v])[1].reshape(T, -1)
            strain0 = ((V[:, vfirst][:, E[:, 0]] - V[:, vfirst][:, E[:, 1]]).norm(dim=-1) - len0).abs() / len0c
        np.savez(out / "legs_init.npz", verts=V.cpu().numpy(), r6d=r6d.detach().cpu().numpy(), t=t.detach().cpu().numpy())
    for it in range(args.iters):
        for g in opt.param_groups:  # fade out over the last 30 %
            g.setdefault("lr0", g["lr"])
            g["lr"] = g["lr0"] * min(1.0, (args.iters - it) / (0.3 * args.iters))
        dv = offset()
        V = posed(dv)
        xy, z = cam.project(point_positions(V, mesh.faces, tr.face, tr.bary))
        rest_len = (P0 + dv)[E[:, 0]].sub((P0 + dv)[E[:, 1]]).norm(dim=-1)
        Vw = V[:, vfirst]
        length = (Vw[:, E[:, 0]] - Vw[:, E[:, 1]]).norm(dim=-1)
        loss = {"track": 10 * track_loss(xy, tr, n), "smooth": 10 * smooth_loss(V),
                "reg": 1000 * pose_regularization((r6d - identity) * reg_j, t, 1.0, 0.01, non_root),
                "depth": depth_loss(z, z_target, tr.visible),
                "rigid": 10 * ((length - rest_len.detach()) / len0c).pow(2).mean()}
        if args.legs or args.limbs:
            loss["near"] = 30 * near_track(xy)
            # Both terms start from the searched pose. "rigid" alone swings the far front leg back to unstretch the belly,
            # through small turns of many joints, so hold the leg's position (free within 2.5 % of the mesh size) and
            # count only strain beyond what that pose already has.
            loss["far"] = 1000 * ((Vw[wall_v] - far0[wall_v]).norm(dim=-1) - 0.025).clamp_min(0).pow(2).sum() / wall_v.sum().clamp_min(1)
            # the image cannot see how far apart the two legs are: without this they pass through each other
            loss["side"] = 1000 * ((cam.project(Vw[:, leg_v])[1].reshape(T, -1) - leg_z0).abs() - 0.005).clamp_min(0).pow(2).mean()
            strain = (length - rest_len.detach()) / len0c
            loss["rigid"] = 10 * (strain.abs() - strain0).clamp_min(0).pow(2).mean()
        if not args.no_shape:
            loss["dv"] = args.w_dv * dv.pow(2).sum(-1).mean() * 100
            loss["iso"] = args.w_iso * ((rest_len - len0) / len0c).pow(2).mean()
        fr = torch.randperm(T, device=dev)[:4]
        rgb, m = renderer(V[fr])
        c = care[fr].float()
        loss["mask"] = ((m - seq.mask[fr]).abs() * c).mean()
        loss["rgb"] = ((rgb - seq.rgb[fr]).abs() * c[..., None]).mean()
        cover = 0.0
        pxy = cam.project(Vw[fr])[0]
        for b, k in enumerate(fr.tolist()):
            q = mask_px[k]
            q = q[m[b].detach()[q[:, 0], q[:, 1]] < 0.5]
            if len(q) == 0:
                continue
            share = len(q) / len(mask_px[k])
            q = q[torch.randperm(len(q), device=dev)[:800]]
            q = q.flip(1).float() + 0.5
            dist = torch.cdist(q, pxy[b].detach())
            if args.legs or args.limbs:
                dist[:, follow_v[k]] = float("inf")
            j = dist.argmin(1)
            cover = cover + share * ((q - pxy[b][j]).norm(dim=-1) / n).mean() / len(fr)
        loss["cover"] = args.w_cover * 10 * cover
        total = sum(loss.values())
        opt.zero_grad()
        if args.safe_shape:
            gu = torch.autograd.grad(loss["mask"] + loss["dv"] + loss["iso"], u, retain_graph=True)[0]
        total.backward()
        if args.safe_shape:
            u.grad = gu
        opt.step()
        if (args.legs or args.limbs) and it == 100:
            np.savez(out / "legs_it100.npz", verts=V.detach().cpu().numpy())
        if it % 50 == 0 or it == args.iters - 1:
            print(f"iter={it} loss={float(total):.5f} " + " ".join(f"{k}={float(v):.5f}" for k, v in loss.items())
                  + f" move={float(dv.norm(dim=-1).mean()):.4f}/{float(dv.norm(dim=-1).max()):.4f}", flush=True)

    with torch.no_grad():
        dv = offset()
        V = posed(dv)
        rest = (P0 + dv)[G].cpu().numpy()

    def ious(verts):
        a = render_in_chunks(renderer, verts)[1] > 0.5
        g = seq.mask > 0.5
        full = (a & g).sum((1, 2)) / (a | g).sum((1, 2))
        vis = (a & g & care).sum((1, 2)) / ((a | g) & care).sum((1, 2))
        return {f"{name}_{part}": round(float(x[sel].mean()), 4) for name, x in (("iou", full), ("iou_visible", vis))
                for part, sel in (("shape_frames", ~hold), ("heldout", hold), ("all", hold | ~hold))}
    stats = {"before": ious(torch.from_numpy(s1["verts"]).to(dev)), "after": ious(V), "holdout": args.holdout, "args": vars(args),
             "shape_move_mean": float(dv.norm(dim=-1).mean()), "shape_move_max": float(dv.norm(dim=-1).max())}
    V, tt = V.cpu().numpy(), t.detach().cpu().numpy()
    if args.out_seq:
        c, s = write_seq(src, Path(args.out_seq), rest, Camera.from_json(src / "camera.json").image_size)
        V, tt = (V - c) * s, tt * s
    np.savez(out / "stage1.npz", r6d=r6d.detach().cpu().numpy(), t=tt.astype(np.float32), verts=V.astype(np.float32), frozen=s1["frozen"])
    json.dump(stats, open(out / "refine.json", "w"), indent=1)
    print(json.dumps({k: stats[k] for k in ("before", "after", "shape_move_mean", "shape_move_max")}, indent=1))


if __name__ == "__main__":
    main()

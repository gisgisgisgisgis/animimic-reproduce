"""Grow or split bones where the Stage 1 fit misses the video (TODO 1 of 12/10: the video decides where the rig grows).

After a Stage 1 fit (<seq>/stage1.npz), measure per surface vertex how far the fit is from the video:
  track    the tracked points lifted onto the rest mesh vs. where the fit puts them, in pixels (visible frames);
  silhouette  a vertex the fit projects outside the video's mask (distance to the mask), and video mask pixels no
           vertex covers (their distance to the nearest projected vertex, charged to that vertex).
Per frame a vertex takes the larger of the two; over the clip, the mean of its worst `--top_frames` share of frames
(a mouth that opens in a few frames counts as much as a leg that is off all the time). The track error is spread over
the surface by a few smoothing steps, since tracks are sparse.

Regions: vertices whose error is above max(--abs_px, median + --k_mad x MAD), connected over the surface, at least
--min_verts large. The worst --max_new regions (by summed error) each get one new joint:
  the bone that drives the region now (skin-weight vote) is b. If the region wraps around b's line (its centre is near
  the line) it is a part of b that needs to bend on its own: starting past b's end (a tail tip), a child bone from b's
  tail to the region's far end ("extend"); centred partway along b (an ear), b is split at the error-weighted middle
  of the region ("split"; b's far part and its children hang from the new joint). Otherwise the region lies beside b (a lower jaw
  under the muzzle bone): a new bone branches from b where the region attaches (the mean of its vertices nearest b's
  parent joint, moved inside the body) to the region's error-weighted centre ("branch").
UniRig's skin model then predicts the weights of the grown skeleton (pipeline step `errgrow`), and Stage 1 runs again.

  python scripts/grow_from_error.py --seq <seq> --src <seq>/skeleton_raw_data.before_densify.npz \\
      --dst <seq>/skeleton/raw_data.npz --tag g1
Writes <dst>, <seq>/grow/<tag>.json (regions, new joints) and <seq>/grow/<tag>_error.npz/.png (the error map).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from animamimic.losses import point_positions  # noqa: E402
from animamimic.sequence import load_sequence  # noqa: E402


def vertex_error(seq, verts_t, top_frames, smooth_steps):
    """(V,) error in pixels and (T, V) per frame."""
    T, V = verts_t.shape[:2]
    cam, size = seq.camera, seq.camera.image_size
    tr = seq.tracks
    faces = seq.mesh.faces
    err = torch.zeros(T, V)
    # track residuals, splatted to the face's vertices by barycentric weight
    pts = point_positions(verts_t, faces, tr.face, tr.bary)
    xy, _ = cam.project(pts)
    res = (xy - tr.xy).norm(dim=-1) * tr.visible  # (T, N)
    fv = faces[tr.face]  # (N, 3)
    acc = torch.zeros(T, V)
    wsum = torch.zeros(T, V)
    for k in range(3):
        w = tr.bary[:, k][None] * tr.visible
        acc.index_add_(1, fv[:, k], res * w)
        wsum.index_add_(1, fv[:, k], w)
    track = torch.where(wsum > 0, acc / wsum.clamp_min(1e-9), torch.zeros_like(acc))
    has = (wsum > 0).float()
    # spread over the surface (tracks are sparse): average over neighbours, keeping where tracks are
    nbr = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    nbr = torch.cat([nbr, nbr.flip(1)])
    for _ in range(smooth_steps):
        s = torch.zeros(T, V).index_add_(1, nbr[:, 0], track[:, nbr[:, 1]] * has[:, nbr[:, 1]])
        c = torch.zeros(T, V).index_add_(1, nbr[:, 0], has[:, nbr[:, 1]])
        fill = torch.where(c > 0, s / c.clamp_min(1e-9), torch.zeros_like(s))
        track = torch.where(has > 0, track, fill)
        has = torch.maximum(has, (c > 0).float())
    # silhouette
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    sil = torch.zeros(T, V)
    for t in range(T):
        m = seq.mask[t].cpu().numpy() > 0.5
        p, _ = cam.project(verts_t[t])
        p = p.cpu().numpy()
        ij = np.clip(np.round(p[:, ::-1] - 0.5).astype(int), 0, size - 1)  # (row, col)
        outside = distance_transform_edt(~m)  # distance to the mask, 0 inside
        e = outside[ij[:, 0], ij[:, 1]]
        covered = np.zeros_like(m)
        covered[ij[:, 0], ij[:, 1]] = True
        from scipy.ndimage import binary_dilation
        covered = binary_dilation(covered, iterations=2)
        miss = np.argwhere(m & ~covered)
        if len(miss):
            d, near = cKDTree(ij).query(miss)
            np.maximum.at(e, near, d)
        sil[t] = torch.from_numpy(e).float()
    geom = torch.maximum(track, sil)
    color = color_error(seq, verts_t)
    k = max(1, int(round(top_frames * T)))
    return {"geom": geom.topk(k, dim=0).values.mean(0), "color": color.topk(k, dim=0).values.mean(0)}, \
        {"geom": geom, "color": color}


def color_error(seq, verts_t, chunk=4):
    """(T, V): per frame, the mean |render - video| colour (0-1, channel mean) over the pixels where a face of the
    vertex is the visible one. An open mouth is a few pixels of silhouette but a dark, pink patch where the render
    shows a closed muzzle."""
    from animamimic.render import PyTorch3DRenderer
    dev = seq.rgb.device if torch.cuda.is_available() else torch.device("cpu")
    r = PyTorch3DRenderer(seq.mesh, seq.camera, torch.device("cuda") if torch.cuda.is_available() else dev,
                          faces_per_pixel=1)
    T, V = verts_t.shape[:2]
    faces = seq.mesh.faces
    out = torch.zeros(T, V)
    for s in range(0, T, chunk):
        v = verts_t[s:s + chunk].to(r.device)
        meshes = r.base.extend(v.shape[0]).update_padded(v)
        frag = r.rasterizer(meshes)
        rgb = r.phong(frag, meshes)[..., :3].cpu()
        p2f = frag.pix_to_face[..., 0].cpu()  # packed: batch b's faces are offset by b * F
        for b in range(v.shape[0]):
            t = s + b
            f = p2f[b]
            ok = (f >= 0) & (seq.mask[t] > 0.5)
            face = f[ok] - b * faces.shape[0]
            e = (rgb[b][ok] - seq.rgb[t][ok]).abs().mean(-1)
            acc, cnt = torch.zeros(V), torch.zeros(V)
            for k in range(3):
                acc.index_add_(0, faces[face, k], e)
                cnt.index_add_(0, faces[face, k], torch.ones_like(e))
            out[t] = torch.where(cnt > 0, acc / cnt.clamp_min(1), torch.zeros_like(acc))
    return out


def focus_map(seq, verts_t, focus_v, dilate, chunk=4):
    """(T, H, W) uint8: pixels where a face with a focus vertex is the visible one at the fit's pose, dilated by
    `dilate` x image size pixels (so it also covers where the part should be, e.g. a closed mouth vs an open one)."""
    from animamimic.render import PyTorch3DRenderer
    import torch.nn.functional as F
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    r = PyTorch3DRenderer(seq.mesh, seq.camera, dev, faces_per_pixel=1)
    faces = seq.mesh.faces
    hot_face = torch.from_numpy(focus_v)[faces].any(1)
    T = verts_t.shape[0]
    size = seq.camera.image_size
    rad = max(1, int(round(dilate * size)))
    out = []
    for s in range(0, T, chunk):
        v = verts_t[s:s + chunk].to(dev)
        meshes = r.base.extend(v.shape[0]).update_padded(v)
        p2f = r.rasterizer(meshes).pix_to_face[..., 0].cpu()
        for b in range(v.shape[0]):
            f = p2f[b]
            m = torch.zeros_like(f, dtype=torch.float32)
            ok = f >= 0
            m[ok] = hot_face[f[ok] - b * faces.shape[0]].float()
            out.append(m)
    m = torch.stack(out)[:, None]
    if focus_v.any():
        m = F.max_pool2d(m, 2 * rad + 1, stride=1, padding=rad)
    return (m[:, 0] > 0).numpy().astype(np.uint8)


def weld(verts, tol=1e-6):
    """Vertex -> id shared by vertices at the same position (a glb splits the surface along UV seams)."""
    q = np.round(np.asarray(verts) / tol).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    return inv.reshape(-1)


def robust_z(x):
    """(x - median) / (1.4826 MAD) over the vertices with evidence (x > 0); 0 where there is none."""
    seen = x[x > 0]
    if not len(seen):
        return np.zeros_like(x), 0.0, 0.0
    med = float(np.median(seen))
    mad = max(float(np.median(np.abs(seen - med))) * 1.4826, 1e-9)
    return np.where(x > 0, (x - med) / mad, 0.0), med, mad


def regions(err, faces, verts, floors, k_mad, min_verts):
    """Connected regions of vertices where some signal is far above its typical value: robust z > k_mad and above
    the signal's floor. Returns the regions (worst first, by summed score) and the per-vertex score (max z)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    stats, zs, hot = {}, [], None
    for name, x in err.items():
        x = x.numpy()
        z, med, mad = robust_z(x)
        h = (z > k_mad) & (x > floors[name])
        stats[name] = {"median_seen": med, "mad_seen": mad, "seen": float((x > 0).mean()), "hot": int(h.sum())}
        zs.append(z)
        hot = h if hot is None else hot | h
    score = np.max(zs, axis=0)
    w = weld(verts)
    n = w.max() + 1
    hot_w = np.zeros(n, bool)
    np.logical_or.at(hot_w, w, hot)
    hot = hot_w[w]  # a welded vertex is hot if any of its copies is
    f = w[faces.numpy()]
    ed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    ed = ed[hot_w[ed[:, 0]] & hot_w[ed[:, 1]]]
    g = coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), shape=(n, n))
    _, lab_w = connected_components(g, directed=False)
    lab = lab_w[w]
    out = []
    for c in np.unique(lab[hot]):
        idx = np.where((lab == c) & hot)[0]
        if len(idx) >= min_verts:
            out.append(idx)
    out.sort(key=lambda idx: -score[idx].sum())
    return out, stats, score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--src", required=True, help="UniRig skeleton npz of the current rig")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--tag", default=None, help="name of this round; default g<n>, n = rounds so far + 1")
    ap.add_argument("--stage1", default=None, help="default <seq>/stage1.npz")
    ap.add_argument("--top_frames", type=float, default=0.25)
    ap.add_argument("--smooth_steps", type=int, default=10)
    ap.add_argument("--abs_px", type=float, default=0.0, help="geometry error floor in pixels; 0 = image size / 128")
    ap.add_argument("--abs_color", type=float, default=0.08, help="colour error floor (0-1)")
    ap.add_argument("--k_mad", type=float, default=4.0)
    ap.add_argument("--min_verts", type=float, default=0.003, help="smallest region, fraction of the vertices")
    ap.add_argument("--max_new", type=int, default=2)
    ap.add_argument("--split_band", type=float, default=0.2, help="split b when the pivot is this far from its ends")
    ap.add_argument("--prune", type=int, default=1, help="1: remove the joints the last Stage 1 froze (merge_by loss: "
                    "the video did not need them) before growing")
    ap.add_argument("--regrow_tol", type=float, default=0.03, help="do not grow a joint again within this distance "
                    "(fraction of the model size) of a grown joint that was pruned")
    ap.add_argument("--focus", type=int, default=0, help="1: write grow/<tag>_focus.npz for Stage 1's w_focus term")
    ap.add_argument("--no_grow", type=int, default=0, help="1: a control: choose the regions and placements as usual "
                    "(and write the focus map), but keep the rig as it is, so the next Stage 1 differs only by w_focus")
    ap.add_argument("--focus_dilate", type=float, default=1 / 48, help="focus map dilation, fraction of the image size")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    seq_dir = Path(args.seq)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    seq = load_sequence(seq_dir, dev)
    seq.mesh.verts, seq.mesh.faces = seq.mesh.verts.cpu(), seq.mesh.faces.cpu()
    seq.camera = seq.camera.to("cpu")
    for k in ("face", "bary", "xy", "visible"):
        setattr(seq.tracks, k, getattr(seq.tracks, k).cpu())
    seq.mask, seq.rgb = seq.mask.cpu(), seq.rgb.cpu()
    verts_t = torch.from_numpy(np.load(args.stage1 or seq_dir / "stage1.npz")["verts"]).float()
    V = verts_t.shape[1]
    size = seq.camera.image_size
    err, per_frame = vertex_error(seq, verts_t, args.top_frames, args.smooth_steps)
    floors = {"geom": args.abs_px or size / 128, "color": args.abs_color}
    regs, stats, score = regions(err, seq.mesh.faces, seq.mesh.verts.numpy(), floors, args.k_mad,
                                 max(10, int(args.min_verts * V)))
    out_dir = seq_dir / "grow"
    out_dir.mkdir(exist_ok=True)
    args.tag = args.tag or f"g{len(list(out_dir.glob('g*.json'))) + 1}"
    np.savez(out_dir / f"{args.tag}_error.npz", score=score, **{k: v.numpy() for k, v in err.items()},
             **{f"{k}_per_frame": v.numpy().astype(np.float16) for k, v in per_frame.items()})

    # skeleton in UniRig's frame
    from densify_skeleton import load_source_rig
    d = dict(np.load(args.src, allow_pickle=True))
    J, Tl, P = d["joints"].astype(np.float64), d["tails"].astype(np.float64), list(d["parents"])
    names = [str(n) for n in d["names"]]
    mats = d["matrix_local"].copy()
    M, scale, verts_raw, skin_idx, skin_w = load_source_rig(seq_dir / "rigged.glb", d)
    verts_raw = verts_raw[:, :3]
    tet = np.load(seq_dir / "tet.npz")
    inside = (np.c_[tet["verts"][tet["tets"]].mean(1), np.ones(len(tet["tets"]))] @ M)[:, :3]
    from scipy.spatial import cKDTree
    in_tree = cKDTree(inside)
    lo, hi = d["vertices"].min(0), d["vertices"].max(0)
    e = np.clip(score, 0, None)
    dom = skin_idx[np.arange(V), skin_w.argmax(1)]

    # prune: the joints the last fit froze (their freezing did not raise the video loss), never a root
    s1 = np.load(args.stage1 or seq_dir / "stage1.npz")
    pruned = set()
    if args.prune and "frozen" in s1.files:
        from animamimic.gltf_rig import RiggedGLB
        g = RiggedGLB(seq_dir / "rigged.glb")
        glb_names = [g.g.nodes[n].name for n in g.joint_nodes]
        pruned = {names.index(glb_names[j]) for j in np.where(s1["frozen"])[0] if P[names.index(glb_names[j])] is not None}

    def live(j):
        while j in pruned:
            j = P[j]
        return j

    # grown joints pruned in earlier rounds: do not grow them again
    history = [json.load(open(f)) for f in sorted(out_dir.glob("g*.json"), key=lambda f: int(f.stem[1:]))
               if f.stem[1:].isdigit() and f.stem != args.tag]
    dead = [np.asarray(x["at"]) for h in history for x in h.get("pruned_joints", []) if x["name"].startswith("grow_")]
    tol = args.regrow_tol * scale

    added, rows, skipped, acted = [], [], [], []
    n0 = len(J)
    J, Tl, mats = list(J), list(Tl), list(mats)
    kept = (list(J), [x.copy() for x in Tl], list(P), list(mats), list(names))
    for r, idx in enumerate(regs):
        if len(added) >= args.max_new:
            break
        w = e[idx]
        votes = np.bincount(dom[idx], weights=w, minlength=n0)
        b = live(int(np.argmax(votes)))
        head, tail = J[b], Tl[b]
        # where the region attaches: its vertices nearest b's parent joint (toward the body; a jaw hinges at the back
        # of the mouth, while UniRig's muzzle bone may start at the nose)
        anchor = J[P[b]] if P[b] is not None else head
        dist_head = np.linalg.norm(verts_raw[idx] - anchor, axis=1)
        near = idx[np.argsort(dist_head)[:max(5, len(idx) // 20)]]
        pivot = inside[in_tree.query(verts_raw[near].mean(0))[1]]
        centre = inside[in_tree.query((verts_raw[idx] * w[:, None]).sum(0) / w.sum())[1]]
        seg = tail - head
        L = float(np.linalg.norm(seg))
        axis = seg / max(L, 1e-12)
        rel = verts_raw[idx] - head
        u_v = rel @ axis / max(L, 1e-12)  # where each region vertex lies along b (0 head, 1 tail)
        radial = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
        c_rel = (rel * w[:, None]).sum(0) / w.sum()
        side = float(np.linalg.norm(c_rel - (c_rel @ axis) * axis))  # region centre's distance from b's line
        # the middle of the region's error along b: where b should bend (an ear's error covers the whole ear)
        um = float(np.average(np.clip(u_v, 0, 1.5), weights=w))
        on_axis = side < 0.5 * float(np.percentile(radial, 90))
        u, off = um, side
        k = len(J)
        if on_axis and um >= 1 - args.split_band:
            # past b's end (a tail tip): a child from b's tail to the region's far end
            at = tail.copy()
            far = verts_raw[idx][np.argmax(u_v)]
            J.append(at)
            Tl.append(np.clip(inside[in_tree.query(far)[1]], lo, hi))
            P.append(b)
            kind = "extend"
        elif on_axis and um > args.split_band:
            # along b (an ear): split b in the middle of the error, so it can bend there
            at = head + um * seg
            J.append(at)
            Tl.append(tail.copy())
            Tl[b] = at.copy()
            P.append(b)
            for c in range(len(P) - 1):  # b's children that start on its far part hang from the new joint
                if P[c] == b and np.linalg.norm(J[c] - head) > np.linalg.norm(at - head):
                    P[c] = k
            kind = "split"
        else:
            # beside b (a lower jaw under the muzzle): a branch from where the region attaches, to its centre
            at = np.clip(pivot, lo, hi)
            J.append(at)
            tip = np.clip(centre, lo, hi)
            if np.linalg.norm(tip - at) < 1e-3 * scale:
                tip = at + (at - head) / max(np.linalg.norm(at - head), 1e-9) * 0.05 * scale
            Tl.append(tip)
            P.append(b)
            kind = "branch"
        if any(np.linalg.norm(J[-1] - q) < tol for q in dead):  # grown here before and pruned: the video did not need it
            if kind == "split":
                Tl[b] = Tl[-1].copy()
                for c in range(len(P) - 1):
                    if P[c] == k:
                        P[c] = b
            J.pop(), Tl.pop(), P.pop()
            skipped.append({"region": r, "bone": names[b], "kind": kind})
            print(f"region {r}: bone {names[b]} -> {kind} skipped (grown and pruned before)")
            continue
        m = mats[b].copy()
        m[:3, 3] = J[-1]
        mats.append(m)
        names.append(f"grow_{args.tag}_{len(added)}")
        added.append(k)
        acted.append(idx)
        rows.append({"region": r, "verts": int(len(idx)), "score_sum": float(w.sum()), "score_mean": float(w.mean()),
                     **{f"{k}_mean": float(err[k].numpy()[idx].mean()) for k in err},
                     "bone": names[b], "kind": kind, "new_joint": names[-1], "u_mid": u, "side": off, "on_axis": bool(on_axis)})
        print(f"region {r}: {len(idx)} verts, mean z {w.mean():.1f}, bone {names[b]} -> {kind} ({names[-1]})")

    if args.no_grow:  # control: the same regions (acted, focus), the rig unchanged
        J, Tl, P, mats, names = kept
        added = []
    # a parent must come before its children: reorder if a split re-parented earlier joints
    order, seen = [], set()

    def visit(j):
        if j in seen:
            return
        if P[j] is not None:
            visit(P[j])
        seen.add(j)
        order.append(j)
    for j in range(len(J)):
        visit(j)
    order = [o for o in order if o not in pruned]
    new_of = {o: i for i, o in enumerate(order)}
    n = len(order)
    skin = np.zeros((d["skin"].shape[0], n), dtype=d["skin"].dtype)
    for i, o in enumerate(order):
        if o < n0:
            skin[:, i] = d["skin"][:, o]
    parents = np.empty(n, dtype=object)
    parents[:] = [None if P[o] is None else new_of[live(P[o])] for o in order]
    d.update(joints=np.asarray([J[o] for o in order], np.float32), tails=np.asarray([Tl[o] for o in order], np.float32),
             parents=parents, names=np.asarray([names[o] for o in order]),
             matrix_local=np.asarray([mats[o] for o in order], np.float32), skin=skin)
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    if Path(args.dst).is_symlink():  # an earlier round's, linked into this step's folder read-only
        Path(args.dst).unlink()
    np.savez(args.dst, **d)
    # where the next Stage 1 should look harder (its w_focus term): this round's grown regions and every earlier
    # round's, as vertices and as a per-frame image mask at this fit's poses
    focus_v = np.zeros(V, bool)
    fmap = np.zeros((1, 1, 1), np.uint8)
    if args.focus:
        for idx in acted:
            focus_v[idx] = True
        for f in out_dir.glob("g*_focus.npz"):
            if f.stem != f"{args.tag}_focus":
                prev = np.load(f)["verts"]
                if len(prev) == V:
                    focus_v |= prev
        fmap = focus_map(seq, verts_t, focus_v, args.focus_dilate)
        np.savez_compressed(out_dir / f"{args.tag}_focus.npz", verts=focus_v, map=fmap)
    changed = bool(pruned or added or (args.no_grow and acted and args.focus))  # control: refit with w_focus
    info = {"tag": args.tag, "signals": stats, "floors": floors, "k_mad": args.k_mad, "regions": rows,
            "regions_found": len(regs), "skipped": skipped,
            "focus_verts": int(focus_v.sum()), "focus_px_per_frame": float(fmap.reshape(len(fmap), -1).sum(1).mean()), "joints_before": n0, "joints_after": n,
            "no_grow": bool(args.no_grow), "pruned_joints": [{"name": names[j], "at": [float(x) for x in J[j]]} for j in sorted(pruned)],
            "changed": changed}
    if not changed:  # the next stage1 reuses this fit instead of fitting the same rig again (see steps.stage1)
        import shutil
        for f in ("stage1.npz", "stage1.json", "stage1_vs_video.mp4"):
            if (seq_dir / f).exists():
                shutil.copyfile(seq_dir / f, out_dir / f"{args.tag}_{f}")
    json.dump(info, open(out_dir / f"{args.tag}.json", "w"), indent=1)
    save_picture(seq, verts_t, torch.from_numpy(np.clip(score, 0, None)), regs[:args.max_new], out_dir / f"{args.tag}_error.png")
    print(f"{n0} -> {n} joints (pruned {len(pruned)}, grew {len(added)}); wrote {args.dst}")


def save_picture(seq, verts_t, err, regs, path):
    """The reference frame with the rest mesh's vertices colored by error (red = high), new regions outlined."""
    from PIL import Image, ImageDraw
    ref = seq.tracks.ref
    img = (seq.rgb[ref].cpu().numpy() * 255).astype(np.uint8)
    im = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(im)
    p, z = seq.camera.project(verts_t[ref])
    p = p.numpy()
    e = err.numpy()
    s = np.clip(e / max(np.percentile(e, 99), 1e-6), 0, 1)
    for i in np.argsort(-z.numpy())[::7]:  # far first, a subsample
        c = (int(255 * s[i]), int(80 * (1 - s[i])), int(255 * (1 - s[i])))
        dr.point((float(p[i, 0]), float(p[i, 1])), fill=c)
    for r, idx in enumerate(regs):
        q = p[idx]
        dr.rectangle([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()], outline=(0, 200, 0), width=2)
        dr.text((q[:, 0].min(), q[:, 1].min() - 12), f"region {r}", fill=(0, 150, 0))
    im.save(path)


if __name__ == "__main__":
    main()

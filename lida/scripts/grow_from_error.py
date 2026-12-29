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
  the bone that drives the region now (skin-weight vote) is b. The pivot is where the region attaches: the mean of the
  region's vertices nearest b's head, moved to the nearest point inside the body. If the pivot lies along b (not near
  its ends and close to the bone), b is split there (a new joint on b, b's far part and children hang from it);
  otherwise a new bone branches from b at the pivot, pointing to the region's error-weighted centre.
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
    per_frame = torch.maximum(track, sil)
    k = max(1, int(round(top_frames * T)))
    total = per_frame.topk(k, dim=0).values.mean(0)
    return total, per_frame


def regions(err, faces, V, abs_px, k_mad, min_verts):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = err.numpy()
    med = float(np.median(e))
    mad = float(np.median(np.abs(e - med))) * 1.4826
    thr = max(abs_px, med + k_mad * mad)
    hot = e > thr
    f = faces.numpy()
    ed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    ed = ed[hot[ed[:, 0]] & hot[ed[:, 1]]]
    g = coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), shape=(V, V))
    _, lab = connected_components(g, directed=False)
    out = []
    for c in np.unique(lab[hot]):
        idx = np.where((lab == c) & hot)[0]
        if len(idx) >= min_verts:
            out.append(idx)
    out.sort(key=lambda idx: -e[idx].sum())
    return out, {"threshold_px": thr, "median_px": med, "mad_px": mad}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--src", required=True, help="UniRig skeleton npz of the current rig")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--tag", default=None, help="name of this round; default g<n>, n = rounds so far + 1")
    ap.add_argument("--stage1", default=None, help="default <seq>/stage1.npz")
    ap.add_argument("--top_frames", type=float, default=0.25)
    ap.add_argument("--smooth_steps", type=int, default=10)
    ap.add_argument("--abs_px", type=float, default=0.0, help="error floor in pixels; 0 = image size / 128")
    ap.add_argument("--k_mad", type=float, default=4.0)
    ap.add_argument("--min_verts", type=float, default=0.003, help="smallest region, fraction of the vertices")
    ap.add_argument("--max_new", type=int, default=2)
    ap.add_argument("--split_band", type=float, default=0.2, help="split b when the pivot is this far from its ends")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    seq_dir = Path(args.seq)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    seq = load_sequence(seq_dir, dev)
    seq.mesh.verts, seq.mesh.faces = seq.mesh.verts.cpu(), seq.mesh.faces.cpu()
    seq.camera = seq.camera.to("cpu")
    for k in ("face", "bary", "xy", "visible"):
        setattr(seq.tracks, k, getattr(seq.tracks, k).cpu())
    seq.mask = seq.mask.cpu()
    verts_t = torch.from_numpy(np.load(args.stage1 or seq_dir / "stage1.npz")["verts"]).float()
    V = verts_t.shape[1]
    size = seq.camera.image_size
    err, per_frame = vertex_error(seq, verts_t, args.top_frames, args.smooth_steps)
    abs_px = args.abs_px or size / 128
    regs, stats = regions(err, seq.mesh.faces, V, abs_px, args.k_mad, max(10, int(args.min_verts * V)))
    out_dir = seq_dir / "grow"
    out_dir.mkdir(exist_ok=True)
    args.tag = args.tag or f"g{len(list(out_dir.glob('g*.json'))) + 1}"
    np.savez(out_dir / f"{args.tag}_error.npz", err=err.numpy(), per_frame=per_frame.numpy().astype(np.float16))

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
    e = err.numpy()
    dom = skin_idx[np.arange(V), skin_w.argmax(1)]

    added, rows = [], []
    n0 = len(J)
    J, Tl, mats = list(J), list(Tl), list(mats)
    for r, idx in enumerate(regs[:args.max_new]):
        w = e[idx]
        votes = np.bincount(dom[idx], weights=w, minlength=n0)
        b = int(np.argmax(votes))
        head, tail = J[b], Tl[b]
        dist_head = np.linalg.norm(verts_raw[idx] - head, axis=1)
        near = idx[np.argsort(dist_head)[:max(5, len(idx) // 20)]]
        pivot = inside[in_tree.query(verts_raw[near].mean(0))[1]]
        centre = inside[in_tree.query((verts_raw[idx] * w[:, None]).sum(0) / w.sum())[1]]
        seg = tail - head
        L = float(np.linalg.norm(seg))
        u = float(np.clip((pivot - head) @ seg / max(L * L, 1e-12), 0, 1))
        off = float(np.linalg.norm(head + u * seg - pivot))
        k = len(J)
        if args.split_band < u < 1 - args.split_band and off < 0.3 * L:
            at = head + u * seg
            J.append(at)
            Tl.append(tail.copy())
            Tl[b] = at.copy()
            P.append(b)
            for c in range(len(P) - 1):  # b's children that start on its far part hang from the new joint
                if P[c] == b and c != k and np.linalg.norm(J[c] - head) > np.linalg.norm(at - head):
                    P[c] = k
            kind = "split"
        else:
            at = np.clip(pivot, lo, hi)
            J.append(at)
            tip = np.clip(centre, lo, hi)
            if np.linalg.norm(tip - at) < 1e-3 * scale:
                tip = at + (at - head) / max(np.linalg.norm(at - head), 1e-9) * 0.05 * scale
            Tl.append(tip)
            P.append(b)
            kind = "branch"
        m = mats[b].copy()
        m[:3, 3] = J[-1]
        mats.append(m)
        names.append(f"grow_{args.tag}_{r}")
        added.append(k)
        rows.append({"region": r, "verts": int(len(idx)), "error_sum": float(w.sum()), "error_mean_px": float(w.mean()),
                     "bone": names[b], "kind": kind, "new_joint": names[-1], "u_on_bone": u})
        print(f"region {r}: {len(idx)} verts, mean error {w.mean():.1f} px, bone {names[b]} -> {kind} ({names[-1]})")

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
    new_of = {o: i for i, o in enumerate(order)}
    n = len(J)
    skin = np.zeros((d["skin"].shape[0], n), dtype=d["skin"].dtype)
    for i, o in enumerate(order):
        if o < n0:
            skin[:, i] = d["skin"][:, o]
    parents = np.empty(n, dtype=object)
    parents[:] = [None if P[o] is None else new_of[P[o]] for o in order]
    d.update(joints=np.asarray([J[o] for o in order], np.float32), tails=np.asarray([Tl[o] for o in order], np.float32),
             parents=parents, names=np.asarray([names[o] for o in order]),
             matrix_local=np.asarray([mats[o] for o in order], np.float32), skin=skin)
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    if Path(args.dst).is_symlink():  # an earlier round's, linked into this step's folder read-only
        Path(args.dst).unlink()
    np.savez(args.dst, **d)
    info = {"tag": args.tag, **stats, "regions": rows, "regions_found": len(regs), "joints_before": n0,
            "joints_after": n, "error_px": {"median": float(np.median(e)), "p95": float(np.percentile(e, 95)),
                                           "max": float(e.max())}}
    json.dump(info, open(out_dir / f"{args.tag}.json", "w"), indent=1)
    save_picture(seq, verts_t, err, regs[:args.max_new], out_dir / f"{args.tag}_error.png")
    print(f"{n0} -> {n} joints; wrote {args.dst}")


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

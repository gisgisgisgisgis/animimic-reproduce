"""Why do the far legs cross? Splits the legs of a side-on quadruped into near/far x front/back, then reports how
many tracked points land on each leg, and, per result, how far each foot moves along the camera's depth axis
(invisible in the input view) versus in the image plane, and in how many frames a far foot passes in front of the
near foot of the same pair (the X seen from the front or back).

Legs are the four largest connected pieces of the rest mesh below the belly line as seen from the input camera
(--belly, a fraction of the image-space height from the top); the mesh is welded first, since an image-to-3D mesh
stores every UV-seam vertex several times. Front/back is by image x (the animal faces +x, as the camel does),
near/far by each leg's mean rest depth. Splitting a pair at its median depth instead cuts both legs in two when they
sit nearly side by side in depth, as the camel's front legs do. Feet are the lowest 15% of each leg.
Units: % of the model size. --plot writes the four legs over frame 0 to check the split; --front_view draws each
result's legs as seen from the front or back (camera depth across, height up), one row per result, to see the X.

  python tests/leg_crossing.py --seq data/real_camel --result outputs/real_camel/actionmesh.npz \
      outputs/real_camel/stage1.npz outputs/real_camel_uniform/stage1.npz --out outputs/real_camel/leg_crossing.json \
      --plot outputs/real_camel/leg_groups.png --front_view outputs/real_camel/leg_depth_view.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.losses import lift_query_points  # noqa: E402


def leg_pieces(verts, faces, leg, size):
    """The four largest connected pieces of the welded mesh among the `leg` vertices, as boolean vertex masks."""
    key = np.round(verts / (size * 1e-5)).astype(np.int64)  # weld vertices that share a position (UV seams)
    weld = np.unique(key, axis=0, return_inverse=True)[1].ravel()
    f = faces[leg[faces].all(1)]
    e = weld[np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])]
    n = int(weld.max()) + 1
    lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]
    lab = np.where(leg, lab[weld], -1)
    ids, cnt = np.unique(lab[lab >= 0], return_counts=True)
    order = np.argsort(-cnt)
    if len(order) < 4 or cnt[order[3]] < 0.3 * cnt[order[0]]:
        sys.exit(f"expected four legs below the belly line, found pieces of {sorted(cnt.tolist(), reverse=True)[:6]} "
                 "vertices; legs that touch there merge into one piece, so try a larger --belly")
    return [lab == ids[i] for i in order[:4]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--result", nargs="+", required=True)
    ap.add_argument("--belly", type=float, default=0.6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot", default=None, help="png: the four legs over frame 0")
    ap.add_argument("--front_view", default=None, help="png: the legs seen from the front, per result and frame")
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 4, 8, 12], help="frames for --front_view")
    ap.add_argument("--names", nargs="+", default=None, help="row labels for --front_view, one per --result")
    args = ap.parse_args()
    seq = Path(args.seq)
    mesh = RiggedGLB(seq / "rigged.glb").mesh()
    cam = Camera.from_json(seq / "camera.json")
    V0 = mesh.verts
    xy0, z0 = cam.project(V0)
    x, y, z = xy0[:, 0].numpy(), xy0[:, 1].numpy(), z0.numpy()
    ymin, ymax = y.min(), y.max()
    size = float((V0.max(0).values - V0.min(0).values).max())
    leg = y > ymin + args.belly * (ymax - ymin)
    pieces = sorted(leg_pieces(V0.numpy(), mesh.faces.numpy(), leg, size), key=lambda s: x[s].mean())
    groups = {}
    for pair, two in (("back", pieces[:2]), ("front", pieces[2:])):
        near, far = sorted(two, key=lambda s: z[s].mean())
        groups[f"{pair}_near"], groups[f"{pair}_far"] = near, far
    feet = {}
    for k, sel in groups.items():
        ys = y[sel]
        feet[k] = sel & (y > np.quantile(ys, 0.85))
    for k, sel in groups.items():
        print(f"{k:11s} {int(sel.sum()):6d} vertices, image x {x[sel].min():5.0f}..{x[sel].max():5.0f} px, "
              f"rest depth {100 * z[sel].mean() / size:6.2f}% (foot {100 * z[feet[k]].mean() / size:6.2f}%)")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        img = plt.imread(seq / "frame0.png")
        fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
        ax.imshow(img, extent=(0, cam.image_size, cam.image_size, 0))
        for (k, sel), c in zip(groups.items(), ("tab:blue", "tab:orange", "tab:green", "tab:red")):
            ax.scatter(x[sel][::20], y[sel][::20], s=1, c=c, label=k)
        ax.legend(markerscale=8, loc="upper right")
        ax.set_axis_off()
        fig.savefig(args.plot, bbox_inches="tight")

    tr = np.load(seq / "tracks.npz")
    keep, face, _ = lift_query_points(V0, mesh.faces, cam, torch.from_numpy(tr["xy"][0]).float())
    vis = tr["visible"][:, keep.numpy()]
    fverts = mesh.faces[face].numpy()  # (N, 3)
    report = {"tracks_total": int(keep.sum()), "legs": {}}
    for k, sel in groups.items():
        on = sel[fverts].any(1)
        report["legs"][k] = {"vertices": int(sel.sum()), "image_x_px": [round(float(x[sel].min())), round(float(x[sel].max()))],
                             "rest_depth_pct": round(100 * float(z[sel].mean()) / size, 2), "tracks": int(on.sum()),
                             "tracks_visible_half_the_clip": int((vis[:, on].mean(0) > 0.5).sum())}
    print("tracks per leg:", {k: (v["tracks"], v["tracks_visible_half_the_clip"]) for k, v in report["legs"].items()})

    for path in args.result:
        V = torch.from_numpy(np.load(path)["verts"]).float()
        xy, zz = cam.project(V)
        view = V @ cam.R + cam.T  # camera-space positions; columns 0, 1 in the image plane, 2 along the view
        view0 = V0 @ cam.R + cam.T
        r = {}
        for k, sel in feet.items():
            d = view[:, sel].mean(1) - view0[sel].mean(0)  # (T, 3) foot displacement from rest
            r[k] = {"depth_axis_max_pct": round(100 * float(d[:, 2].abs().max()) / size, 2),
                    "image_plane_max_pct": round(100 * float(d[:, :2].norm(dim=-1).max()) / size, 2)}
        cross = {}
        for pair in ("front", "back"):
            zn = view[:, feet[f"{pair}_near"], 2].mean(1)
            zf = view[:, feet[f"{pair}_far"], 2].mean(1)
            gap0 = float(view0[feet[f"{pair}_far"], 2].mean() - view0[feet[f"{pair}_near"], 2].mean())
            cross[pair] = {"rest_gap_pct": round(100 * gap0 / size, 2),
                           "min_gap_pct": round(100 * float((zf - zn).min()) / size, 2),
                           "frames_far_in_front_of_near": int((zf < zn).sum())}
        report[path] = {"feet": r, "crossing": cross}
        print(path)
        for k, v in r.items():
            print(f"  {k:11s} foot moves {v['depth_axis_max_pct']:5.2f}% along the view, "
                  f"{v['image_plane_max_pct']:5.2f}% in the image")
        for pair, c in cross.items():
            print(f"  {pair} pair: far-near depth gap {c['rest_gap_pct']}% at rest, min {c['min_gap_pct']}%, "
                  f"far foot in front in {c['frames_far_in_front_of_near']}/{V.shape[0]} frames")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
    if args.front_view:
        front_view(args, cam, groups, size)


def front_view(args, cam, groups, size):
    """Rows: results. Columns: for each frame, the back pair then the front pair, camera depth across (the input
    camera on the left) and height up, in % of the model size, on the same scale in every panel of a pair."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(zip(groups, ("tab:blue", "tab:orange", "tab:green", "tab:red")))
    views = [(torch.from_numpy(np.load(p)["verts"]).float() @ cam.R + cam.T).numpy() * 100 / size for p in args.result]
    names = args.names or [f"{Path(p).parent.name}/{Path(p).stem}" for p in args.result]
    lims = {}
    for pair in ("back", "front"):
        sel = groups[f"{pair}_near"] | groups[f"{pair}_far"]
        pts = np.concatenate([v[args.frames][:, sel].reshape(-1, 3) for v in views])
        lo, hi = pts.min(0) - 1, pts.max(0) + 1
        lims[pair] = ((lo[2], hi[2]), (lo[1], hi[1]))
    R, C = len(views), len(args.frames)
    fig, axs = plt.subplots(R, 2 * C, figsize=(1.9 * 2 * C, 3.4 * R), dpi=110, squeeze=False)
    for r, v in enumerate(views):
        for c, t in enumerate(args.frames):
            for p, pair in enumerate(("back", "front")):
                ax = axs[r, 2 * c + p]
                for k in (f"{pair}_near", f"{pair}_far"):
                    sel = groups[k]
                    ax.scatter(v[t, sel, 2][::10], v[t, sel, 1][::10], s=0.3, c=colors[k], label=k.replace("_", " "))
                ax.set_xlim(*lims[pair][0])
                ax.set_ylim(*lims[pair][1])
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{pair}, frame {t}", fontsize=8)
                if r == 0 and c == 0:
                    ax.legend(markerscale=12, fontsize=6, loc="upper right")
        axs[r, 0].set_ylabel(names[r], fontsize=9)
    fig.suptitle("legs seen from the front / back: camera depth across (input camera on the left), height up; "
                 "the far leg (orange / red) passing left of the near leg is the X", fontsize=9)
    fig.savefig(args.front_view, bbox_inches="tight")


if __name__ == "__main__":
    main()

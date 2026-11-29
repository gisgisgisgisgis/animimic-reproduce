"""Why do the far legs cross? Splits the legs of a side-on quadruped into near/far x front/back, then reports how
many tracked points land on each leg, and, per result, how far each foot moves along the camera's depth axis
(invisible in the input view) versus in the image plane, and in how many frames a far foot passes in front of the
near foot of the same pair (the X seen from the front or back).

Legs are the vertices in the lower part of the rest mesh as seen from the input camera (below --belly, a fraction
of the image-space height from the top); front/back is split at the largest gap in image x, near/far at the
median rest depth of each pair. Feet are the lowest 15% of each leg. Units: % of the model size.

  python tests/leg_crossing.py --seq data/real_camel --result outputs/real_camel/actionmesh.npz \
      outputs/real_camel/stage1.npz outputs/real_camel_uniform/stage1.npz --out outputs/real_camel/leg_crossing.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.losses import lift_query_points  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--result", nargs="+", required=True)
    ap.add_argument("--belly", type=float, default=0.6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seq = Path(args.seq)
    mesh = RiggedGLB(seq / "rigged.glb").mesh()
    cam = Camera.from_json(seq / "camera.json")
    V0 = mesh.verts
    xy0, z0 = cam.project(V0)
    x, y, z = xy0[:, 0].numpy(), xy0[:, 1].numpy(), z0.numpy()
    ymin, ymax = y.min(), y.max()
    leg = y > ymin + args.belly * (ymax - ymin)
    xs = np.sort(x[leg])
    cut = xs[np.argmax(np.diff(xs))] + 1e-6  # largest gap in x between the back and front legs
    groups = {}
    for pair, sel in (("back", leg & (x < cut)), ("front", leg & (x >= cut))):
        zm = np.median(z[sel])
        groups[f"{pair}_near"] = sel & (z < zm)
        groups[f"{pair}_far"] = sel & (z >= zm)
    feet = {}
    for k, sel in groups.items():
        ys = y[sel]
        feet[k] = sel & (y > np.quantile(ys, 0.85))
    size = float((V0.max(0).values - V0.min(0).values).max())

    tr = np.load(seq / "tracks.npz")
    keep, face, _ = lift_query_points(V0, mesh.faces, cam, torch.from_numpy(tr["xy"][0]).float())
    vis = tr["visible"][:, keep.numpy()]
    fverts = mesh.faces[face].numpy()  # (N, 3)
    report = {"tracks_total": int(keep.sum()), "legs": {}}
    for k, sel in groups.items():
        on = sel[fverts].any(1)
        report["legs"][k] = {"vertices": int(sel.sum()), "tracks": int(on.sum()),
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


if __name__ == "__main__":
    main()

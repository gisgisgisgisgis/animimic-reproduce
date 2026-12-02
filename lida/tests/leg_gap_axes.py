"""Left-right gaps between the legs, and front/back crossing, measured along three axes: the camera depth axis (what
tests/leg_crossing.py uses) and two estimates of the body's own left-right axis (animamimic.legs.lateral_axis, and the
mirror-symmetry normal that bake_texture.py found). A camel that stands obliquely to the camera turns the fore-aft
offset of two legs into a fake "gap" along camera depth, so meshes with different yaw must be compared on body axes.

  .venv/bin/python tests/leg_gap_axes.py --seq data/real_camel --result outputs/real_camel/stage1_arap.npz ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.legs import lateral_axis, split_legs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--result", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seq = Path(args.seq)
    mesh, cam = RiggedGLB(seq / "rigged.glb").mesh(), Camera.from_json(seq / "camera.json")
    v = mesh.verts.numpy()
    size = float((v.max(0) - v.min(0)).max())
    g = split_legs(mesh.verts, mesh.faces, cam)
    y = cam.project(mesh.verts)[0][:, 1].numpy()
    foot = {k: s & (y > np.quantile(y[s], 0.85)) for k, s in g.items()}
    low = {k: s & (y > np.quantile(y[s], 0.5)) for k, s in g.items()}
    view = cam.R[:, 2].numpy().astype(float)
    axes = {"camera_depth": view, "body_from_legs": lateral_axis(v, cam, g),
            "body_from_mirror": np.array(json.load(open(seq / "texture_baked.json"))["mirror_normal"], float)}
    report = {}
    for name, n in axes.items():
        n = n * np.sign(n @ view)  # far side positive
        r = {"angle_to_view_deg": round(float(np.degrees(np.arccos(np.clip(n @ view, -1, 1)))), 1)}
        for p in ("front", "back"):
            for lab, part in (("feet", foot), ("lower", low)):
                r[f"rest_{p}_{lab}_pct"] = round(100 * float((v[part[p + "_far"]].mean(0) - v[part[p + "_near"]].mean(0)) @ n) / size, 2)
        for f in args.result:
            P = np.load(f)["verts"]
            for p in ("front", "back"):
                d = 100 * ((P[:, foot[p + "_far"]].mean(1) - P[:, foot[p + "_near"]].mean(1)) @ n) / size
                r[f"{f}:{p}"] = {"crossing_frames": int((d < 0).sum()), "min_gap_pct": round(float(d.min()), 2)}
        report[name] = r
        print(name, json.dumps(r, ensure_ascii=False))
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

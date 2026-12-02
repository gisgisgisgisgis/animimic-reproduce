"""How far each leg leans sideways. For every leg: the foot's position relative to the top of the leg, along the
body's own left-right axis, compared with the rest pose; the largest change over the frames, in % of the model size.
tests/leg_crossing.py only sees legs that pass each other; a leg can lean a lot without crossing.

  .venv/bin/python tests/leg_tilt.py --seq data/real_camel --result outputs/real_camel/stage1_arap.npz ...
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
    ap.add_argument("--result", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seq = Path(args.seq)
    mesh, cam = RiggedGLB(seq / "rigged.glb").mesh(), Camera.from_json(seq / "camera.json")
    v = mesh.verts.numpy()
    size = float((v.max(0) - v.min(0)).max())
    g = split_legs(mesh.verts, mesh.faces, cam)
    y = cam.project(mesh.verts)[0][:, 1].numpy()
    n = lateral_axis(v, cam, g)
    n = n * np.sign(n @ cam.R[:, 2].numpy())
    foot = {k: s & (y > np.quantile(y[s], 0.85)) for k, s in g.items()}
    top = {k: s & (y < np.quantile(y[s], 0.15)) for k, s in g.items()}
    rel = lambda X, k: (X[..., foot[k], :].mean(-2) - X[..., top[k], :].mean(-2)) @ n
    rep = {}
    for f in args.result:
        P = np.load(f)["verts"]
        rep[f] = {}
        for k in g:
            d = 100 * (rel(P, k) - rel(v, k)) / size
            i = int(np.abs(d).argmax())
            rep[f][k] = {"max_pct": round(float(abs(d[i])), 1), "frame": i, "mean_pct": round(float(np.abs(d).mean()), 1)}
        print(f, {k: (r["max_pct"], r["mean_pct"]) for k, r in rep[f].items()}, "(max, mean)",
              "avg of the four: max %.1f mean %.1f" % (np.mean([r["max_pct"] for r in rep[f].values()]), np.mean([r["mean_pct"] for r in rep[f].values()])))
    if args.out:
        json.dump(rep, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

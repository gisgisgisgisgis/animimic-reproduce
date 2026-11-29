"""How much each joint of a Stage 1 fit actually bends, to find joints that could be merged into their parent.

The advisor's 2026-11-26 idea is a dense initial rig whose unneeded joints merge during optimization. A joint
whose local rotation stays near identity in every frame bends nothing relative to its parent, so merging it
(giving its vertices to the parent) would not change the fit. This prints, per joint, the largest local rotation
over the clip (degrees, relative to the rest pose) and the largest local translation, and counts the joints
under a few thresholds. Run in the `animamimic` env:

  python tests/joint_motion.py --seq data/real_camel_dense --result outputs/real_camel_dense/stage1.npz \
      --out outputs/real_camel_dense/joint_motion.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.rig import rotation_6d_to_matrix  # noqa: E402


def angle_deg(R):
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return torch.rad2deg(torch.arccos(cos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--result", required=True, help="stage1.npz (r6d, t)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    glb = RiggedGLB(Path(args.seq) / "rigged.glb")
    names = [glb.g.nodes[n].name or f"joint_{j}" for j, n in enumerate(glb.joint_nodes)]
    d = np.load(args.result)
    R = rotation_6d_to_matrix(torch.from_numpy(d["r6d"]).double())  # (T, J, 3, 3), local, relative to rest
    t = torch.from_numpy(d["t"]).double()  # (T, J, 3), local translation
    rot_max = angle_deg(R).amax(0).numpy()
    rot_change = angle_deg(R[:1].transpose(-1, -2) @ R).amax(0).numpy()  # motion over the clip, from frame 0
    trans_max = t.norm(dim=-1).amax(0).numpy()
    J = len(names)
    rows = [{"joint": j, "name": names[j], "parent": int(glb.parents[j]), "rot_max_deg": round(float(rot_max[j]), 2),
             "rot_change_deg": round(float(rot_change[j]), 2), "trans_max": round(float(trans_max[j]), 5)}
            for j in range(J)]
    counts = {f"rot_max<{a}deg": int((rot_max < a).sum()) for a in (1, 2, 5)}
    counts.update({f"rot_change<{a}deg": int((rot_change < a).sum()) for a in (1, 2, 5)})
    split = [r for r in rows if "_s" in r["name"]]
    print(f"{J} joints; median largest local rotation {np.median(rot_max):.1f} deg, median change over the clip "
          f"{np.median(rot_change):.1f} deg")
    print("counts:", counts)
    if split:
        print(f"split pieces ({len(split)}): median largest rotation "
              f"{np.median([r['rot_max_deg'] for r in split]):.1f} deg, "
              f"{sum(r['rot_max_deg'] < 2 for r in split)} under 2 deg")
    if args.out:
        json.dump({"counts": counts, "joints": rows}, open(args.out, "w"), indent=1, ensure_ascii=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

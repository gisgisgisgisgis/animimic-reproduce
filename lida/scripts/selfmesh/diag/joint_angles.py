"""Per-frame angles of chosen joints of a Stage 1 result (relative to the rest pose).
  .venv/bin/python joint_angles.py <seq dir with rigged.glb + joint_limits.json> <stage1.npz> joint [joint ...]
hinge joints (from joint_limits.json): angle about the hinge axis times flex_sign (opening/flexion positive) and the
off-axis angle; other joints: total rotation angle. Also prints how many (frame, joint) values sit on a limit."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.limits import JointLimits, axis_angle_to_matrix, hinge_angle, matrix_to_axis_angle  # noqa: E402
from animamimic.rig import rotation_6d_to_matrix  # noqa: E402

seq, res, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
glb = RiggedGLB(str(seq / "rigged.glb"))
jn = [glb.g.nodes[n].name for n in glb.joint_nodes]
spec = json.load(open(seq / "joint_limits.json"))["joints"] if (seq / "joint_limits.json").exists() else {}
z = np.load(res)
R = rotation_6d_to_matrix(torch.tensor(z["r6d"], dtype=torch.float64))
print(f"{len(jn)} joints, {R.shape[0]} frames")
for n in names:
    j = jn.index(n)
    L = spec.get(n, {})
    if L.get("type") == "hinge":
        ax = torch.tensor(L["axis"], dtype=torch.float64)[None]
        ax = ax / ax.norm()
        th = hinge_angle(R[:, j:j + 1], ax)[:, 0]
        off = matrix_to_axis_angle(axis_angle_to_matrix(ax * th[:, None]).transpose(-1, -2) @ R[:, j]).norm(dim=-1)
        flex = th * L.get("flex_sign", 1)
        print(f"{n:12s} hinge [{L['lo_deg']}, {L['hi_deg']}] off<= {L['off_deg']}:")
        print("   flex deg ", " ".join(f"{math.degrees(x):5.1f}" for x in flex.tolist()))
        print("   off  deg ", " ".join(f"{math.degrees(x):5.1f}" for x in off.tolist()))
    else:
        a = matrix_to_axis_angle(R[:, j]).norm(dim=-1)
        lim = f" max {L['max_deg']}" if L else ""
        print(f"{n:12s} ball{lim}:")
        print("   angle deg", " ".join(f"{math.degrees(x):5.1f}" for x in a.tolist()))
        if "jaw" in spec and n in ("lower_lip",):  # signed part about the jaw's hinge axis (opening positive)
            ax = torch.tensor(spec["jaw"]["axis"], dtype=torch.float64)[None]
            th = hinge_angle(R[:, j:j + 1], ax / ax.norm())[:, 0] * spec["jaw"].get("flex_sign", 1)
            print("   about jaw axis", " ".join(f"{math.degrees(x):5.1f}" for x in th.tolist()))
if spec:
    lim = JointLimits(seq / "joint_limits.json", jn, "cpu", torch.float64)
    print("values on a limit:", lim.at_bound(torch.tensor(z["r6d"], dtype=torch.float64)), "of", R.shape[0] * len(spec))

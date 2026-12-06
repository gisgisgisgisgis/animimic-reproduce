"""animamimic/limits.py: projection onto per-joint ranges of motion.  .venv/bin/python -m pytest tests/test_limits.py"""
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.limits import JointLimits, axis_angle_to_matrix, hinge_angle, matrix_to_axis_angle  # noqa: E402
from animamimic.rig import matrix_to_rotation_6d, rotation_6d_to_matrix  # noqa: E402

N = torch.nn.functional.normalize(torch.tensor([0.3, 0.1, -0.9]), dim=0)


def limits(tmp_path):
    spec = {"joints": {"knee": {"type": "hinge", "axis": N.tolist(), "lo_deg": -10, "hi_deg": 120, "off_deg": 4},
                       "ear": {"type": "ball", "max_deg": 30}}}
    p = tmp_path / "limits.json"
    p.write_text(json.dumps(spec))
    return JointLimits(p, ["root", "knee", "ear"], "cpu", torch.float64)


def pose(rots):
    R = torch.stack([axis_angle_to_matrix(torch.tensor(w, dtype=torch.float64)) for w in rots])[None]
    return matrix_to_rotation_6d(R).clone(), torch.zeros(1, len(rots), 3, dtype=torch.float64)


def test_axis_angle_round_trip():
    w = torch.tensor([[0.3, -1.2, 0.5], [1e-8, 0, 0], [0, 2.5, 0]], dtype=torch.float64)
    assert torch.allclose(matrix_to_axis_angle(axis_angle_to_matrix(w)), w, atol=1e-6)


def test_inside_the_limits_nothing_changes(tmp_path):
    L = limits(tmp_path)
    r6d, t = pose([[0.4, 0.2, 0.1], (N * math.radians(60)).tolist(), [0.1, 0.2, 0.0]])
    before = rotation_6d_to_matrix(r6d).clone()
    L.project(r6d, t)
    assert torch.allclose(rotation_6d_to_matrix(r6d), before, atol=1e-6)


def test_hinge_is_clamped_and_kept_on_its_axis(tmp_path):
    L = limits(tmp_path)
    side = torch.nn.functional.normalize(torch.linalg.cross(N, torch.tensor([1.0, 0, 0], dtype=N.dtype)), dim=0)
    wrong_way = axis_angle_to_matrix(side * math.radians(20)) @ axis_angle_to_matrix(N * math.radians(-40))
    r6d, t = pose([[0, 0, 0], matrix_to_axis_angle(wrong_way).tolist(), [0, 0, 0]])
    t[0, 1] = torch.tensor([0.01, 0.02, 0.03], dtype=torch.float64)
    L.project(r6d, t)
    R = rotation_6d_to_matrix(r6d)[0, 1]
    theta = hinge_angle(R[None], N[None].double())[0]
    off = matrix_to_axis_angle(axis_angle_to_matrix(N.double() * theta).T @ R).norm()
    assert abs(math.degrees(theta) + 10) < 1e-4 and math.degrees(off) < 4 + 1e-4
    assert abs(float(t[0, 1] @ N.double())) < 1e-12
    assert torch.allclose(rotation_6d_to_matrix(r6d)[0, 0], torch.eye(3, dtype=torch.float64), atol=1e-9)  # root free


def test_ball_is_clamped(tmp_path):
    L = limits(tmp_path)
    r6d, t = pose([[0, 0, 0], [0, 0, 0], [0.0, 0.0, math.radians(70)]])
    L.project(r6d, t)
    w = matrix_to_axis_angle(rotation_6d_to_matrix(r6d)[0, 2])
    assert abs(math.degrees(float(w.norm())) - 30) < 1e-4 and w[2] > 0
    assert L.at_bound(r6d) == 1

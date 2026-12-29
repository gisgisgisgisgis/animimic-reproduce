"""Rig controllers on the synthetic strip (tests/strip.py): the elbow bends in the video, joints 2 and 3 drive no skin.
CPU, about two minutes."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strip import make_strip  # noqa: E402

from animamimic.merge import frame_video_loss, joint_gradients, loss_merge_costs, pick_batch, posed  # noqa: E402
from animamimic.rigctl import initial_live  # noqa: E402
from animamimic.stage1 import Stage1Config, run_stage1  # noqa: E402

FAST = dict(lr=0.01, batch_frames=4, w_smooth=0.0, log_every=10 ** 9)


def fit(seq, **kw):
    log_every = kw.pop("log_every")
    torch.manual_seed(0)
    return run_stage1(seq, Stage1Config(**kw), torch.device("cpu"), "raster", log_every=log_every, log=lambda *a: None)


def test_costs_and_gradients_at_the_true_pose():
    seq, r6d, t, rig, _, vt = make_strip()
    none = torch.zeros(4, dtype=torch.bool)
    base = frame_video_loss(posed(rig, seq.mesh.verts, r6d, t, none), vt)
    costs = loss_merge_costs(rig, seq.mesh.verts, r6d, t, none, [1, 2, 3], vt, base, 2)
    assert costs[1] > 0.01 and costs[2] < 1e-6 and costs[3] < 1e-6
    assert pick_batch(costs, rig.parents, 1e-3, 5) == [2]  # 3 is 2's child, so not in the same round
    # with the elbow frozen, the video pulls on it and not on the skinless joints
    g = joint_gradients(rig, seq.mesh.verts, r6d, t, torch.tensor([False, True, True, True]), vt)
    assert g[1] > 1e-3 and g[2] < 1e-9 and g[3] < 1e-9


def test_initial_live_by_name():
    _, _, _, rig, _, _ = make_strip(["bone_0", "bone_0_s1", "fill_0", "bone_1"])
    assert initial_live(rig, "original").tolist() == [True, False, False, True]
    assert initial_live(rig, "roots").tolist() == [True, False, False, False]


def test_loss_merge_keeps_the_elbow():
    seq, *_ = make_strip()
    res = fit(seq, iters=400, merge_at=150, merge_by="loss", merge_refit=30, merge_eps=0.05, merge_batch=0.5, **FAST)
    assert res["frozen"].tolist() == [False, False, True, True]


def test_growcut_grows_the_elbow_back_and_not_the_skinless_joints():
    seq, *_ = make_strip()
    res = fit(seq, iters=300, merge_at=50, merge_by="growcut", grow_from="roots", merge_refit=30, merge_eps=0.05,
              merge_batch=0.5, grow_batch=1.0, grow_tau=0.0, **FAST)
    assert res["frozen"].tolist() == [False, False, True, True], res["merge_rounds"]
    assert 1 in res["merge_rounds"][0]["grown"]


def test_growcut_from_all_cuts_the_skinless_joints():
    seq, *_ = make_strip()
    res = fit(seq, iters=300, merge_at=100, merge_by="growcut", grow_from="all", merge_refit=30, merge_eps=0.05,
              merge_batch=0.5, **FAST)
    assert res["frozen"].tolist() == [False, False, True, True], res["merge_rounds"]

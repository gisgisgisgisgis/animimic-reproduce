"""Rig controllers on the synthetic strip (tests/strip.py): the elbow bends in the video, joints 2 and 3 drive no skin.
CPU, about two minutes."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strip import make_strip  # noqa: E402

from animamimic.merge import (  # noqa: E402
    focus_loss, frame_video_loss, joint_gradients, local_merge_costs, loss_merge_costs, pick_batch, posed,
)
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


def test_local_costs_at_the_true_pose():
    seq, r6d, t, rig, _, vt = make_strip()
    none = torch.zeros(4, dtype=torch.bool)
    costs = local_merge_costs(rig, seq.mesh.verts, r6d, t, none, [1, 2, 3], vt, 2)
    assert costs[1] > 0.03 and costs[2] < 1e-6 and costs[3] < 1e-6, costs


def test_focus_loss_is_a_mean_over_the_region():
    m_t = torch.zeros(1, 8, 8)
    m = m_t.clone()
    m[0, 0, :2] = 1.0  # wrong on 2 pixels
    focus = torch.zeros(1, 8, 8)
    focus[0, 0, :4] = 1.0
    assert torch.allclose(focus_loss(None, m, None, m_t, focus), torch.tensor([0.5]))
    assert torch.allclose(focus_loss(None, m, None, m_t, torch.zeros(1, 8, 8)), torch.tensor([0.0]))


def test_loss_merge_local_keeps_the_elbow():
    seq, *_ = make_strip()
    res = fit(seq, iters=400, merge_at=150, merge_by="loss", merge_cost="local", merge_refit=30, merge_batch=0.5,
              **FAST)
    assert res["frozen"].tolist() == [False, False, True, True]


def test_learned_skin_drops_the_wrongly_skinned_vertices():
    """Joint 1 (named as a grown joint) is also given 80% of the vertices just left of it, which do not bend in the
    video. Learning its skin from the video takes them back and keeps the ones right of it."""
    seq, *_ = make_strip(["bone_0", "grow_g1_0", "bone_2", "bone_3"])
    x = seq.mesh.verts[:, 0]
    wrong = (x < 0) & (x > -0.2)
    rig = seq.rig
    idx = torch.cat([rig.skin_idx, torch.ones_like(rig.skin_idx)], 1)
    w = torch.cat([rig.skin_w, torch.zeros_like(rig.skin_w)], 1)
    w[wrong] = torch.tensor([0.2, 0.8])
    from animamimic.rig import Rig
    seq.rig = Rig(rig.joints, rig.parents, idx, w, rig.names)
    res = fit(seq, iters=400, learn_skin="grown", skin_radius=0.3, skin_lr=0.1, **FAST)
    s = res["skin"]["w"][:, -2]  # the learned joint's column
    far = wrong & (x < -0.06)  # the vertices next to the elbow may stay blended
    assert s[far].max() < 0.3 and s[wrong].mean() < 0.25, s[wrong]
    assert s[x > 0.05].min() > 0.6, s[x > 0.05]

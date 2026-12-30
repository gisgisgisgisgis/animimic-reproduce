"""Stage 1: optimize joint rotations and translations against the reference video (paper Sec. 3.1)."""
from dataclasses import asdict, dataclass

import torch

from .losses import (
    depth_loss, mean_depth_loss, normalize_depth_targets, point_positions, pose_regularization, smooth_loss, track_loss,
)
from .legs import lateral_axis, leg_joints, out_of_plane_deg, project_to_hinge, split_legs
from .merge import VideoTerms, focus_loss
from .rigctl import Fit, make_controller
from .render import build_renderer
from .skinlearn import LocalSkin, pick_joints
from .rig import IDENTITY_6D, forward_kinematics, identity_pose, linear_blend_skinning
from .sequence import Sequence


@dataclass
class Stage1Config:
    iters: int = 3000
    lr: float = 1e-3  # stated in the paper
    batch_frames: int = 4  # frames rendered per iteration; assumption
    # The paper does not publish these weights or thresholds.
    w_rgb: float = 1.0
    w_mask: float = 1.0
    w_track: float = 10.0
    w_depth: float = 1.0
    w_smooth: float = 10.0
    w_reg: float = 1.0
    rot_max: float = 1.0  # threshold on 6D offsets
    trans_max: float = 0.05  # threshold in units of the normalized mesh
    depth_norm: str = "first_frame"
    depth_mode: str = "points"  # points: Eq. 8 per tracked point. mean: only each frame's mean depth.
    sigma: float = 1e-4  # rasterizer edge softness for L_rgb and L_mask
    # Not in the paper: keep every mesh edge near its rest length (squared relative change). Stops leaf
    # joints that few tracks constrain (snout tip, ear tips, paws) from twisting the surface around them.
    w_rigid: float = 0.0
    # Not in the paper: an extra L_rgb + L_mask averaged only over a per-frame image region (`focus`, (T, H, W) in
    # 0-1; errgrow writes one around the parts it grew bones for). A mouth is a few hundred of the image's pixels, so
    # in the whole-image mean its error, and the pull on a new jaw bone, is lost.
    w_focus: float = 0.0
    # Not in the paper (animamimic/skinlearn.py): learn the skin weights of these joints (grown: the ones errgrow
    # added) near where they act, from the video, together with the pose. skin_radius: how far from the joint's
    # UniRig skin (fraction of the mesh size); skin_lr: Adam step of the weights; w_skin_smooth: on mesh edges.
    learn_skin: str = "none"
    skin_radius: float = 0.06
    skin_lr: float = 0.02
    w_skin_smooth: float = 1.0
    # Not in the paper (advisor, 2026-11-26): start from a dense rig and merge joints during the fit. At iteration
    # merge_at (-1 = off) the joints whose merge moves the surface least are merged one at a time (animamimic/
    # merge.py) until merge_to joints are left or the next merge would move the surface by merge_tol or more
    # (normalized units; 0 = no tolerance limit). A merged joint is held at the identity from then on, which is
    # exactly the same as giving its vertices and children to its parent.
    merge_at: int = -1
    merge_to: int = 0
    merge_tol: float = 0.0
    # merge_by="loss" (not in the paper): from merge_at on, merge in rounds by the rise of the video loss
    # (animamimic/merge.py, quick screen without refitting). Each round merges the cheapest joints whose rise is
    # below merge_eps x the mean per-frame video loss at merge_at (at most merge_batch of the live joints, at least
    # one), then refits for merge_refit iterations. It stops when no joint is cheap enough, or rolls the last round
    # back and stops if the refitted video loss is more than merge_eps_total above that reference. After it stops,
    # the fit runs iters - merge_at more iterations, as many as after a motion merge.
    merge_by: str = "motion"
    merge_eps: float = 0.02
    merge_eps_total: float = 0.05
    merge_refit: int = 100
    merge_batch: float = 0.1
    merge_topk: int = 2
    # merge_cost="local" (not in the paper): judge a joint by the image error it holds down where it acts. The cost is
    # the rise of the per-pixel colour + mask error over the pixels its freezing changes (top-k frame mean), and a
    # joint is cut when that is below merge_eps_local. The global cost (merge_eps x the whole video loss) cuts a jaw
    # or an ear because its pixels are a small part of the loss, however wrong they become.
    merge_cost: str = "global"
    merge_eps_local: float = 0.03
    # merge_by="growcut" (not in the paper; animamimic/rigctl.py): start from grow_from's joints (original = the rig
    # before densify_skeleton.py), and from merge_at (0 if -1) run rounds every merge_refit iterations that cut joints
    # as merge_by="loss" does and grow back the frozen joints with the largest video-loss gradient (grow_batch x live
    # joints per round, only those above grow_tau x the largest live gradient). Stops after grow_rounds rounds, when a
    # round changes nothing, or when the loss has not improved by merge_eps in grow_patience rounds.
    grow_from: str = "original"
    grow_batch: float = 0.1
    grow_tau: float = 0.1
    grow_rounds: int = 20
    grow_patience: int = 3
    # Not in the paper: legs may only swing front-back. The joints that move the legs (animamimic/legs.py) are held
    # to rotations about the body's lateral axis, and their translations to the sagittal plane, by projecting them
    # after every optimizer step. leg_belly: where the legs start, as a fraction of the image height of the mesh.
    leg_hinge: bool = False
    leg_belly: float = 0.6


def run_stage1(seq: Sequence, cfg: Stage1Config, device, backend="auto", log_every=100, log=print, focus=None):
    """focus: (T, H, W) image weights for the w_focus term, or None."""
    T, rig, mesh, cam, tr = seq.num_frames, seq.rig, seq.mesh, seq.camera, seq.tracks
    renderer = build_renderer(mesh, cam, device, backend, cfg.sigma)
    edges = torch.cat([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]).long()
    rest_len = (mesh.verts[edges[:, 0]] - mesh.verts[edges[:, 1]]).norm(dim=-1)
    keep = rest_len > 1e-6
    edges, rest_len = edges[keep], rest_len[keep]
    rest_len = rest_len.clamp_min(0.25 * rest_len.median())  # very short edges would dominate a relative measure
    if not renderer.has_rgb:
        log("[warn] This renderer has no RGB output, so L_rgb is off. Use CUDA for the full loss.")

    z_target = None
    if tr.depth is not None:
        rest = point_positions(mesh.verts[None], mesh.faces, tr.face, tr.bary)[0]
        _, z0 = cam.project(rest)
        z_target = normalize_depth_targets(tr.depth, z0, tr.visible, cfg.depth_norm, tr.ref)

    r6d, t = identity_pose(T, rig.num_joints, device)
    identity = torch.tensor(IDENTITY_6D, device=device, dtype=r6d.dtype)
    r6d.requires_grad_(True)
    t.requires_grad_(True)
    non_root = torch.tensor([j for j, p in enumerate(rig.parents) if p >= 0], device=device, dtype=torch.long)
    frozen = torch.zeros(rig.num_joints, dtype=torch.bool, device=device)
    ctl = make_controller(cfg)
    vt = None
    if ctl.needs_video:
        vt = VideoTerms(renderer, mesh.faces, cam, tr, z_target, seq.mask, seq.rgb,
                        {"track": cfg.w_track, "depth": cfg.w_depth, "mask": cfg.w_mask, "rgb": cfg.w_rgb,
                         "focus": cfg.w_focus}, cfg.depth_mode, focus if cfg.w_focus > 0 else None)
    skin = None
    learn = pick_joints(rig, cfg.learn_skin)
    if learn:
        skin = LocalSkin(rig, mesh.verts, mesh.faces, learn, cfg.skin_radius)
        log(f"learn skin of {len(learn)} joints: " + ", ".join(f"{r['name']} ({r['verts']} verts)" for r in skin.report()))

    def make_opt():
        groups = [{"params": [r6d, t]}]
        if skin is not None:
            groups.append({"params": skin.params(), "lr": cfg.skin_lr})
        return torch.optim.Adam(groups, lr=cfg.lr)
    fit = Fit(rig, mesh.verts, r6d, t, frozen, identity, cfg, vt, make_opt, log)
    ctl.setup(fit)
    hinge_joints, hinge_axis = None, None
    if cfg.leg_hinge:
        groups = split_legs(mesh.verts.cpu(), mesh.faces.cpu(), cam, cfg.leg_belly)
        hinge_joints = torch.tensor(leg_joints(rig, groups), device=device, dtype=torch.long)
        hinge_axis = torch.tensor(lateral_axis(mesh.verts.cpu(), cam, groups), device=device, dtype=r6d.dtype)
        log(f"leg hinge: {len(hinge_joints)} joints {hinge_joints.tolist()}, lateral axis {hinge_axis.tolist()}")

    history = []
    it = 0
    while it < fit.end:
        if skin is not None:
            fit.rig = skin.rig(detach=True)  # the controllers measure costs with the current weights
        ctl.before_iter(it, fit)
        rig_now = skin.rig() if skin is not None else rig
        A_r, A_t = forward_kinematics(rig_now, r6d, t)
        verts = linear_blend_skinning(rig_now, mesh.verts, A_r, A_t)

        xy, z = cam.project(point_positions(verts, mesh.faces, tr.face, tr.bary))
        terms = {
            "track": track_loss(xy, tr, cam.image_size),
            "smooth": smooth_loss(verts),
            "reg": pose_regularization(r6d - identity, t, cfg.rot_max, cfg.trans_max, non_root),
        }
        if skin is not None:
            terms["skin_smooth"] = skin.smooth_loss()
        if cfg.w_rigid > 0:
            length = (verts[:, edges[:, 0]] - verts[:, edges[:, 1]]).norm(dim=-1)
            terms["rigid"] = ((length - rest_len) / rest_len).pow(2).mean()
        if z_target is not None:
            if cfg.depth_mode == "points":
                terms["depth"] = depth_loss(z, z_target, tr.visible)
            elif cfg.depth_mode == "mean":
                terms["depth"] = mean_depth_loss(z, z_target, tr.visible)
            else:
                raise ValueError(cfg.depth_mode)

        frames = torch.randperm(T, device=device)[:cfg.batch_frames]
        rgb_pred, mask_pred = renderer(verts[frames])
        terms["mask"] = (mask_pred - seq.mask[frames]).abs().mean()
        if rgb_pred is not None:
            terms["rgb"] = (rgb_pred - seq.rgb[frames]).abs().mean()
        if focus is not None and cfg.w_focus > 0:
            terms["focus"] = focus_loss(rgb_pred, mask_pred, seq.rgb[frames], seq.mask[frames], focus[frames]).mean()

        loss = sum(getattr(cfg, f"w_{k}") * v for k, v in terms.items())
        fit.opt.zero_grad()
        loss.backward()
        fit.opt.step()
        if skin is not None:
            skin.project()
        if hinge_joints is not None:
            project_to_hinge(r6d, t, hinge_joints, hinge_axis)
        if fit.frozen.any():
            fit.hold_frozen()  # merged joints stay at the identity

        if it % log_every == 0 or it == fit.end - 1:
            row = {"iter": it, "loss": float(loss), **{k: float(v) for k, v in terms.items()}}
            history.append(row)
            log(" ".join(f"{k}={v:.5f}" if k != "iter" else f"iter={v}" for k, v in row.items()))
        it += 1

    with torch.no_grad():
        rig_now = skin.rig(detach=True) if skin is not None else rig
        A_r, A_t = forward_kinematics(rig_now, r6d, t)
        verts = linear_blend_skinning(rig_now, mesh.verts, A_r, A_t)
    return {
        "skin": None if skin is None else {"idx": rig_now.skin_idx.cpu(), "w": rig_now.skin_w.cpu(),
                                           "report": skin.report()},
        "r6d": r6d.detach(), "t": t.detach(), "A_r": A_r, "A_t": A_t,
        "verts": verts, "history": history, "config": asdict(cfg),
        "frozen": fit.frozen.cpu(), **ctl.report(), "iters_run": it,
        "hinge_joints": None if hinge_joints is None else hinge_joints.tolist(),
        "hinge_axis": None if hinge_axis is None else hinge_axis.tolist(),
        "hinge_max_out_of_plane_deg": None if hinge_joints is None
        else float(out_of_plane_deg(r6d.detach()[:, hinge_joints], hinge_axis).max()),
    }

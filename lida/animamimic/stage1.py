"""Stage 1: optimize joint rotations and translations against the reference video (paper Sec. 3.1)."""
from dataclasses import asdict, dataclass

import torch

from .losses import (
    depth_loss, mean_depth_loss, normalize_depth_targets, point_positions, pose_regularization, smooth_loss, track_loss,
)
from .legs import lateral_axis, leg_joints, out_of_plane_deg, project_to_hinge, split_legs
from .merge import greedy_merge
from .render import build_renderer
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
    # Not in the paper: joints whose skin is meant to stretch (a jaw that opens, eyelids that close; comma-separated
    # names). Edges with a vertex weighted at least rigid_free_min to any of them are left out of L_rigid, which
    # otherwise holds the lip corners and lid folds at their rest length and keeps the mouth shut. run_stage1 gets
    # the joint indices as `rigid_free`; this field only records the names.
    rigid_free: str = ""
    rigid_free_min: float = 0.05
    # Not in the paper: the photometric term again, only inside the image box of a few small joints' skin (a jaw),
    # per frame, weight w_part_rgb. The point tracks on a puppy's lower jaw do not follow the mouth opening
    # (2026-12-06), and the whole-image L_rgb hardly notices a few hundred mouth pixels. run_stage1 gets the joint
    # indices as `part_rgb`; this field only records the names.
    w_part_rgb: float = 0.0
    part_rgb: str = ""
    part_rgb_min: float = 0.3
    part_rgb_pad: int = 6
    # Not in the paper (advisor, 2026-11-26): start from a dense rig and merge joints during the fit. At iteration
    # merge_at (-1 = off) the joints whose merge moves the surface least are merged one at a time (animamimic/
    # merge.py) until merge_to joints are left or the next merge would move the surface by merge_tol or more
    # (normalized units; 0 = no tolerance limit). A merged joint is held at the identity from then on, which is
    # exactly the same as giving its vertices and children to its parent.
    merge_at: int = -1
    merge_to: int = 0
    merge_tol: float = 0.0
    # Not in the paper: legs may only swing front-back. The joints that move the legs (animamimic/legs.py) are held
    # to rotations about the body's lateral axis, and their translations to the sagittal plane, by projecting them
    # after every optimizer step. leg_belly: where the legs start, as a fraction of the image height of the mesh.
    leg_hinge: bool = False
    leg_belly: float = 0.6
    # Not in the paper: a range of motion per joint (animamimic/limits.py), from a joint_limits.json that comes with
    # the rig. run_stage1 gets the loaded limits as `limits`; this field only records which file was used.
    joint_limits: str = ""


def run_stage1(seq: Sequence, cfg: Stage1Config, device, backend="auto", log_every=100, log=print, limits=None,
               rigid_free=None, part_rgb=None):
    T, rig, mesh, cam, tr = seq.num_frames, seq.rig, seq.mesh, seq.camera, seq.tracks
    renderer = build_renderer(mesh, cam, device, backend, cfg.sigma)
    edges = torch.cat([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]).long()
    rest_len = (mesh.verts[edges[:, 0]] - mesh.verts[edges[:, 1]]).norm(dim=-1)
    keep = rest_len > 1e-6
    if rigid_free:
        on = torch.isin(rig.skin_idx, torch.as_tensor(rigid_free, device=rig.skin_idx.device))
        stretchy = (rig.skin_w * on).sum(1) >= cfg.rigid_free_min
        free_e = stretchy[edges[:, 0]] | stretchy[edges[:, 1]]
        log(f"L_rigid leaves out {int((free_e & keep).sum())} of {int(keep.sum())} edges "
            f"({int(stretchy.sum())} vertices on joints {list(rigid_free)})")
        keep = keep & ~free_e
    edges, rest_len = edges[keep], rest_len[keep]
    rest_len = rest_len.clamp_min(0.25 * rest_len.median())  # very short edges would dominate a relative measure
    if not renderer.has_rgb:
        log("[warn] This renderer has no RGB output, so L_rgb is off. Use CUDA for the full loss.")

    part_v = None
    if part_rgb and cfg.w_part_rgb > 0:
        on = torch.isin(rig.skin_idx, torch.as_tensor(part_rgb, device=rig.skin_idx.device))
        part_v = torch.nonzero((rig.skin_w * on).sum(1) >= cfg.part_rgb_min).squeeze(1)
        log(f"part L_rgb: {len(part_v)} vertices on joints {list(part_rgb)}, weight {cfg.w_part_rgb}")
    ys_, xs_ = torch.meshgrid(torch.arange(cam.image_size, device=device), torch.arange(cam.image_size, device=device),
                              indexing="ij")

    z_target = None
    if tr.depth is not None:
        rest = point_positions(mesh.verts[None], mesh.faces, tr.face, tr.bary)[0]
        _, z0 = cam.project(rest)
        z_target = normalize_depth_targets(tr.depth, z0, tr.visible, cfg.depth_norm)

    r6d, t = identity_pose(T, rig.num_joints, device)
    identity = torch.tensor(IDENTITY_6D, device=device, dtype=r6d.dtype)
    r6d.requires_grad_(True)
    t.requires_grad_(True)
    opt = torch.optim.Adam([r6d, t], lr=cfg.lr)
    non_root = torch.tensor([j for j, p in enumerate(rig.parents) if p >= 0], device=device, dtype=torch.long)
    frozen = torch.zeros(rig.num_joints, dtype=torch.bool, device=device)
    merge_order, merge_drift = [], None
    hinge_joints, hinge_axis = None, None
    if cfg.leg_hinge:
        groups = split_legs(mesh.verts.cpu(), mesh.faces.cpu(), cam, cfg.leg_belly)
        hinge_joints = torch.tensor(leg_joints(rig, groups), device=device, dtype=torch.long)
        hinge_axis = torch.tensor(lateral_axis(mesh.verts.cpu(), cam, groups), device=device, dtype=r6d.dtype)
        log(f"leg hinge: {len(hinge_joints)} joints {hinge_joints.tolist()}, lateral axis {hinge_axis.tolist()}")

    history = []
    for it in range(cfg.iters):
        if it == cfg.merge_at:
            frozen, merge_order, merge_drift = greedy_merge(
                rig, mesh.verts, r6d.detach(), t.detach(), frozen, cfg.merge_tol if cfg.merge_tol > 0 else float("inf"),
                keep_at_least=max(cfg.merge_to, 1), log=log)
            with torch.no_grad():
                r6d[:, frozen] = identity
                t[:, frozen] = 0.0
        A_r, A_t = forward_kinematics(rig, r6d, t)
        verts = linear_blend_skinning(rig, mesh.verts, A_r, A_t)

        xy, z = cam.project(point_positions(verts, mesh.faces, tr.face, tr.bary))
        terms = {
            "track": track_loss(xy, tr, cam.image_size),
            "smooth": smooth_loss(verts),
            "reg": pose_regularization(r6d - identity, t, cfg.rot_max, cfg.trans_max, non_root),
        }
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
            if part_v is not None:
                with torch.no_grad():  # image box of the part in each rendered frame, padded
                    pxy, _ = cam.project(verts[frames][:, part_v])
                    lo = pxy.min(1).values - cfg.part_rgb_pad
                    hi = pxy.max(1).values + cfg.part_rgb_pad
                    box = ((xs_[None] >= lo[:, 0, None, None]) & (xs_[None] <= hi[:, 0, None, None]) &
                           (ys_[None] >= lo[:, 1, None, None]) & (ys_[None] <= hi[:, 1, None, None])).to(rgb_pred.dtype)
                err = (rgb_pred - seq.rgb[frames]).abs().mean(-1)
                terms["part_rgb"] = (err * box).sum() / box.sum().clamp_min(1.0)

        loss = sum(getattr(cfg, f"w_{k}") * v for k, v in terms.items())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if hinge_joints is not None:
            project_to_hinge(r6d, t, hinge_joints, hinge_axis)
        if limits is not None:
            limits.project(r6d, t)
        if merge_order:
            with torch.no_grad():  # merged joints stay at the identity
                r6d[:, frozen] = identity
                t[:, frozen] = 0.0

        if it % log_every == 0 or it == cfg.iters - 1:
            row = {"iter": it, "loss": float(loss), **{k: float(v) for k, v in terms.items()}}
            history.append(row)
            log(" ".join(f"{k}={v:.5f}" if k != "iter" else f"iter={v}" for k, v in row.items()))

    with torch.no_grad():
        A_r, A_t = forward_kinematics(rig, r6d, t)
        verts = linear_blend_skinning(rig, mesh.verts, A_r, A_t)
    return {
        "r6d": r6d.detach(), "t": t.detach(), "A_r": A_r, "A_t": A_t,
        "verts": verts, "history": history, "config": asdict(cfg),
        "frozen": frozen.cpu(), "merge_order": [(int(j), c) for j, c in merge_order], "merge_drift": merge_drift,
        "hinge_joints": None if hinge_joints is None else hinge_joints.tolist(),
        "hinge_axis": None if hinge_axis is None else hinge_axis.tolist(),
        "hinge_max_out_of_plane_deg": None if hinge_joints is None
        else float(out_of_plane_deg(r6d.detach()[:, hinge_joints], hinge_axis).max()),
        "limits_at_bound": None if limits is None else limits.at_bound(r6d.detach()),
    }

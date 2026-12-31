"""Fast Stage 1 on the CPU: the track, depth, smoothness, pose-limit and rigidity terms of animamimic/stage1.py with the
same weights, but without the two picture terms (L_rgb and L_mask need rendering). A fit takes about a minute.
It is used to read residuals and to try joints.

Residual of a track point in a frame = distance, in px of the 512 picture, between where the fitted mesh puts the point
and where the video has it.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.losses import lift_query_points, normalize_depth_targets, pose_regularization  # noqa: E402
from animamimic.rig import IDENTITY_6D, Rig, forward_kinematics  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", 4)))


class Data:
    """Mesh (coinciding vertices merged), camera and track targets of one sequence. Nothing here knows about a jaw.

    seq: folder with camera.json, depth.npz and <tracks>.npz (layout: animamimic/sequence.py). rig_glb: mesh + skeleton.
    """

    def __init__(self, seq, rig_glb, tracks="tracks", seed=0):
        glb = RiggedGLB(rig_glb)
        v = glb._normalize(glb.verts)
        _, first, inv = np.unique(np.round(v / 1e-5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        self.V = v[first].astype(np.float32)
        F = inv[glb.faces]
        self.F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]

        self.names = [glb.g.nodes[n].name for n in glb.joint_nodes]
        rig = glb.rig()
        W = np.zeros((len(v), len(self.names)), np.float32)
        np.add.at(W, (np.arange(len(v))[:, None], rig.skin_idx.numpy()), rig.skin_w.numpy())
        self.W, self.joints, self.parents = W[first], rig.joints.numpy(), list(rig.parents)

        self.cam = Camera.from_json(f"{seq}/camera.json", "cpu")
        z = np.load(f"{seq}/{tracks}.npz")
        xy, vis = torch.from_numpy(z["xy"]).float(), torch.from_numpy(z["visible"]).bool()
        Vt, Ft = torch.from_numpy(self.V), torch.from_numpy(self.F)
        keep, face, self.bary = lift_query_points(Vt, Ft, self.cam, xy[0])
        self.xy, self.vis, self.T = xy[:, keep], vis[:, keep], len(xy)
        self.tri = Ft[face]  # (N, 3) the triangle each point hangs on
        self.X = (Vt[self.tri] * self.bary[..., None]).sum(1)  # (N, 3) its rest position

        depth = torch.from_numpy(np.load(f"{seq}/depth.npz")["depth"]).float()
        at = (self.xy / depth.shape[-1] * 2 - 1)[:, None]
        raw = torch.nn.functional.grid_sample(depth[:, None], at, align_corners=False)[:, 0, 0]
        self.z = normalize_depth_targets(raw, self.cam.project(self.X)[1], self.vis, "per_frame")

        # All edges, and the random subsets the rigidity and smoothness terms look at.
        F = self.F
        self.edges = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0)
        rng = np.random.default_rng(seed)
        self.e = self.edges[rng.choice(len(self.edges), min(12000, len(self.edges)), replace=False)]
        self.sm = rng.choice(len(self.V), min(3000, len(self.V)), replace=False)
        length = lambda e: np.linalg.norm(self.V[e[:, 0]] - self.V[e[:, 1]], axis=1)  # noqa: E731
        self.elen = np.maximum(length(self.e), 0.25 * np.median(length(self.edges)))

    def model(self):
        return Model(self.joints, self.parents, self.W, self.names)


class Model:
    """A skeleton with dense skin weights W (V, K). free = joints whose skin may stretch (the grown ones)."""

    def __init__(self, joints, parents, W, names, free=None):
        self.joints, self.W = np.asarray(joints, np.float32), np.asarray(W, np.float32)
        self.parents, self.names, self.free = list(parents), list(names), free

    def rig(self):
        """For forward kinematics only: the skin comes from W, not from the rig."""
        return Rig(torch.from_numpy(self.joints), self.parents, None, None)

    def add(self, name, parent, pivot, m):
        """New joint at `pivot`, child of `parent`, taking the share m (V,) of every vertex's weight."""
        W = np.c_[self.W * (1 - m[:, None]), m]
        return Model(np.r_[self.joints, [pivot]], self.parents + [parent], W, self.names + [name],
                     [*(self.free or []), len(self.names)])


def skin_basis(W, v):
    """(V, 4K): posed points = basis @ [R^T; t], one matrix product for all frames (same result as linear_blend_skinning)."""
    W, v = torch.as_tensor(W), torch.as_tensor(v)
    return (W[:, :, None] * torch.cat([v, torch.ones(len(v), 1)], 1)[:, None, :]).reshape(len(v), -1)


def skin(basis, R, t):
    """(T, V, 3) posed points from the joint transforms R (T, K, 3, 3), t (T, K, 3)."""
    T, K = t.shape[:2]
    A = torch.cat([R.transpose(-1, -2), t[:, :, None, :]], 2).reshape(T, K * 4, 3)
    return (basis @ A.permute(1, 0, 2).reshape(K * 4, T * 3)).reshape(-1, T, 3).permute(1, 0, 2)


def project_tracks(D, P, tri=None):
    """Picture position and depth of every track point on the posed vertices P (T, V, 3)."""
    return D.cam.project((P[:, D.tri if tri is None else tri] * D.bary[None, ..., None]).sum(2))


def fit(D, M, iters=1500, lr=6e-3, init=None, trans_max=0.01, w_rigid=10.0):
    """Fit all joint angles to the tracks. -> dict(r6d, t, res (T, N) in px with nan where hidden, pred, terms, loss).

    init: an earlier fit to start from; it may have fewer joints (the new ones then start unrotated).
    """
    K = len(M.parents)
    use = np.unique(np.r_[D.tri.numpy().ravel(), D.e.ravel(), D.sm])  # only the vertices the terms look at
    pos = np.full(len(D.V), -1)
    pos[use] = np.arange(len(use))
    rig, basis = M.rig(), skin_basis(M.W[use] / M.W[use].sum(1, keepdims=True), D.V[use])
    tri, e, sm = (torch.from_numpy(pos[i]) for i in (D.tri.numpy(), D.e, D.sm))
    elen = torch.from_numpy(D.elen).float()
    if M.free:  # the skin of grown joints is meant to stretch: leave its edges out of L_rigid
        ok = ~((M.W[D.e][:, :, M.free].sum(-1) >= 0.05).any(1))
        e, elen = e[ok], elen[ok]

    identity = torch.tensor(IDENTITY_6D).repeat(D.T, K, 1)
    r, t = identity.clone(), torch.zeros(D.T, K, 3)
    if init is not None:
        k0 = init["r6d"].shape[1]
        r[:, :k0], t[:, :k0] = init["r6d"], init["t"]
    r.requires_grad_(True)
    t.requires_grad_(True)
    opt = torch.optim.Adam([r, t], lr=lr)
    not_root = torch.tensor([j for j, p in enumerate(M.parents) if p >= 0])
    nv = D.vis.sum()

    for it in range(iters + 1):
        opt.param_groups[0]["lr"] = lr * (0.5 * (1 + np.cos(np.pi * min(it / iters, 1)))) + 1e-5
        P = skin(basis, *forward_kinematics(rig, r, t))
        xy, z = project_tracks(D, P, tri)
        err = (xy - D.xy).norm(dim=-1)
        s1 = P[1:, sm] - P[:-1, sm]
        s2 = s1[1:] - s1[:-1]
        stretch = ((P[:, e[:, 0]] - P[:, e[:, 1]]).norm(dim=-1) - elen) / elen
        L = dict(
            track=10 * (err * D.vis).sum() / nv / D.cam.image_size,
            depth=((z - D.z).abs() * D.vis).sum() / nv,
            smooth=10 * (s1.pow(2).sum(-1).mean() + s2.pow(2).sum(-1).mean()),
            reg=1000 * pose_regularization(r - identity, t, 1.0, trans_max, not_root),
            rigid=w_rigid * stretch.pow(2).mean(),
        )
        if it == iters:
            break
        opt.zero_grad()
        sum(L.values()).backward()
        opt.step()

    res = err.detach().numpy().copy()
    res[~D.vis.numpy()] = np.nan
    return dict(r6d=r.detach(), t=t.detach(), res=res, pred=xy.detach().numpy(),
                terms={k: float(x) for k, x in L.items()}, loss=float(sum(L.values())))


def pose_all(D, M, f):
    """(T, V, 3) all vertices in the fitted poses."""
    basis = skin_basis(M.W / M.W.sum(1, keepdims=True), D.V)
    return skin(basis, *forward_kinematics(M.rig(), f["r6d"], f["t"])).numpy()

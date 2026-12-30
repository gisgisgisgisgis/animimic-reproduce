"""Learn the skin weights of chosen joints from the video, near where they act (not in the paper).

UniRig predicts skin weights from the shape and the skeleton; it never sees the video. A bone grown where the fit
misses the video (scripts/grow_from_error.py) is skinned the same way, and can be given the wrong vertices: a jaw
bone grown in an open mouth got the whole muzzle, upper jaw included, so turning it moves the snout and cannot close
the mouth. Here, for each chosen joint j, a weight s_v in [0, 1] per vertex near j's skin becomes a Stage 1 variable:

    vertex v follows j by s_v and the rest of its UniRig skin by 1 - s_v
    (the rest renormalized without j; if v had nothing but j, j's parent).

s_v (kept in [0, 1] after every step) starts at UniRig's weight of j, so before any step the rig is UniRig's. Welded copies of a vertex (UV seams) share
one s. A smoothness term on mesh edges keeps s from breaking up. Vertices farther than `radius` from j's skin
(w_j > 0.2) keep UniRig's weights, so the rest of the rig cannot change.
"""
import numpy as np
import torch

from .rig import Rig


def joint_weight(rig: Rig, j):
    return (rig.skin_w * (rig.skin_idx == j)).sum(1)


class LocalSkin:
    def __init__(self, rig: Rig, verts, faces, joints, radius=0.03, seed_w=0.2):
        from scipy.spatial import cKDTree
        self.base, self.joints, self.parts = rig, list(joints), []
        V = verts.shape[0]
        x = verts.detach().cpu().numpy()
        extent = float((x.max(0) - x.min(0)).max())
        _, first, group = np.unique(np.round(x / (1e-5 * extent)).astype(np.int64), axis=0, return_index=True,
                                    return_inverse=True)
        group = group.reshape(-1)
        f = faces.detach().cpu().numpy()
        edges = np.unique(np.sort(group[np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])], 1), axis=0)
        edges = edges[edges[:, 0] != edges[:, 1]]
        dev = rig.skin_w.device
        alphas = []
        for j in self.joints:
            wj = joint_weight(rig, j).detach().cpu().numpy()
            seeds = wj > seed_w
            if not seeds.any():
                seeds = wj >= np.sort(wj)[-min(50, V)]
            near = cKDTree(x[seeds]).query(x, distance_upper_bound=radius * extent)[0] < np.inf
            groups = np.unique(group[near])  # every copy of a near vertex is in
            gi = -np.ones(group.max() + 1, np.int64)
            gi[groups] = np.arange(len(groups))
            cand = np.where(gi[group] >= 0)[0]
            s0 = np.zeros(len(groups))
            np.add.at(s0, gi[group[cand]], wj[cand])
            s0 /= np.bincount(gi[group[cand]], minlength=len(groups))
            e = gi[edges]
            e = e[(e[:, 0] >= 0) & (e[:, 1] >= 0)]
            alphas.append(torch.tensor(s0, dtype=rig.skin_w.dtype, device=dev))
            self.parts.append({
                "j": j, "cand": torch.from_numpy(cand).to(dev), "gi": torch.from_numpy(gi[group[cand]]).to(dev),
                "edges": torch.from_numpy(e).to(dev), "s0": torch.from_numpy(s0).to(dev, rig.skin_w.dtype),
                "parent": rig.parents[j] if rig.parents[j] >= 0 else j,
            })
        self.alpha = [a.requires_grad_(True) for a in alphas]

    def params(self):
        return self.alpha

    def s(self, k):
        return self.alpha[k]

    @torch.no_grad()
    def project(self):
        """After each optimizer step: keep the weights in [0, 1]. (The weights are optimized directly, not through a
        sigmoid: a vertex UniRig gave ~0 would get almost no gradient through one, and could never be taken in.)"""
        for a in self.alpha:
            a.clamp_(0.0, 1.0)

    def rig(self, detach=False):
        """The rig with the current learned weights (two extra skin columns per joint: j and its parent)."""
        idx, w = self.base.skin_idx, self.base.skin_w
        for k, p in enumerate(self.parts):
            j, cand = p["j"], p["cand"]
            s = self.s(k)[p["gi"]]
            if detach:
                s = s.detach()
            V = idx.shape[0]
            idx = torch.cat([idx, torch.full((V, 1), j, device=idx.device, dtype=idx.dtype),
                             torch.full((V, 1), p["parent"], device=idx.device, dtype=idx.dtype)], 1)
            w = torch.cat([w, torch.zeros(V, 2, device=w.device, dtype=w.dtype)], 1)
            wc = w[cand] * (idx[cand] != j)
            tot = wc.sum(1, keepdim=True)
            has = tot[:, 0] > 1e-6
            others = torch.where(has[:, None], wc / tot.clamp_min(1e-6), torch.zeros_like(wc))
            new = torch.cat([others[:, :-2] * (1 - s)[:, None], s[:, None],
                             torch.where(has, torch.zeros_like(s), 1 - s)[:, None]], 1)
            w = w.index_put((cand,), new)
        return Rig(self.base.joints, self.base.parents, idx, w, self.base.names)

    def smooth_loss(self):
        out = 0.0
        for k, p in enumerate(self.parts):
            if len(p["edges"]):
                s = self.s(k)
                out = out + (s[p["edges"][:, 0]] - s[p["edges"][:, 1]]).pow(2).mean()
        return out

    def report(self):
        rows = []
        for k, p in enumerate(self.parts):
            s = self.s(k).detach()
            rows.append({"joint": int(p["j"]), "name": None if self.base.names is None else self.base.names[p["j"]],
                         "verts": int(len(p["cand"])), "groups": int(len(s)),
                         "s0_mean": float(p["s0"].mean()), "s_mean": float(s.mean()),
                         "on_before": int((p["s0"] > 0.5).sum()), "on_after": int((s > 0.5).sum()),
                         "moved": float((s - p["s0"]).abs().mean())})
        return rows


def pick_joints(rig: Rig, which):
    """grown: the joints scripts/grow_from_error.py added (names grow_*); none: no joint."""
    if which in (None, "", "none"):
        return []
    if which == "grown":
        return [j for j, n in enumerate(rig.names or []) if str(n).startswith("grow_")]
    raise ValueError(f"learn_skin {which!r}: none or grown")

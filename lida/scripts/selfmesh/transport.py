"""Move a self-built model's primitives with its skeleton, in torch (differentiable, for fitting) or without grad
(for meshing). Every primitive is attached to the bone that owns it: its geometry is stored in that bone's rest frame
and follows the bone's rotation (minimal rotation from the rest direction), the bone's length (along the bone) and the
part's width scales (the two other axes). Head-attached joints (jaw, eyes, ear bases, lid axes) and the head's
mouth/eye primitives move rigidly with the head frame and the head scales.

Scale groups: torso, neck, head, ear, fore, hind, paw, tail; each has (lateral, up) log-scales.
"""
import numpy as np
import torch

GROUPS = ["torso", "neck", "head", "ear", "fore", "hind", "paw", "tail"]
EYE_PARTS = ("eyeshell", "socket", "fissure")
LOG_SCALE_MAX = 0.5  # part scales stay within exp(+-0.5) = x0.61 .. x1.65
HEAD_ATTACHED = ["jawHinge", "jawTip", "eyeL", "eyeR", "eyeTL", "eyeTR", "earBaseL", "earBaseR"]


def frame_np(d):
    """Rest frame of a bone direction: columns (along, lateral, up) like pa.anatomy.basis, with its fallback."""
    x = d / np.linalg.norm(d)
    y = np.cross([0.0, 0.0, 1.0], x)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross([1.0, 0, 0], x)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def group_of(p):
    b = p.bone
    if b.startswith("ear"):
        return "ear"
    if b.startswith(("fpaw", "hpaw")):
        return "paw"
    if b.startswith(("humerus", "radius", "metacarpus")):
        return "fore"
    if b.startswith(("femur", "tibia", "metatarsus")) and p.group == "limbs":
        return "hind"
    if b.startswith("tail"):
        return "tail"
    if b in ("neck1", "neck2"):
        return "neck"
    if b in ("head", "jaw"):
        return "head"
    return "torso"


def rot_between(d0, d):
    """Minimal rotation taking unit d0 to unit d (batched, torch)."""
    v = torch.cross(d0, d, dim=-1)
    c = (d0 * d).sum(-1, keepdim=True)[..., None]
    vx = torch.zeros(d.shape[:-1] + (3, 3), dtype=d.dtype)
    vx[..., 0, 1], vx[..., 0, 2] = -v[..., 2], v[..., 1]
    vx[..., 1, 0], vx[..., 1, 2] = v[..., 2], -v[..., 0]
    vx[..., 2, 0], vx[..., 2, 1] = -v[..., 1], v[..., 0]
    I = torch.eye(3, dtype=d.dtype).expand_as(vx)
    return I + vx + vx @ vx / (1 + c).clamp_min(1e-6)


def gram_schmidt(M):
    """Orthonormalise the columns of (..., 3, 3)."""
    a, b = M[..., :, 0], M[..., :, 1]
    x = a / a.norm(dim=-1, keepdim=True)
    b = b - (b * x).sum(-1, keepdim=True) * x
    y = b / b.norm(dim=-1, keepdim=True)
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)


class Rig:
    """Rest-pose attachment of a selfmesh.Model's primitives (body, carve, post, eyes) and joints."""

    def __init__(self, model, dtype=torch.float64):
        self.model, self.dt = model, dtype
        self.names = list(model.J)
        J0 = np.array([model.J[n] for n in self.names])
        self.J0 = torch.tensor(J0, dtype=dtype)
        self.ix = {n: i for i, n in enumerate(self.names)}
        bones = model.bones
        self.bnames = [b[0] for b in bones]
        self.bh = torch.tensor([self.ix[b[1]] for b in bones])
        self.bt = torch.tensor([self.ix[b[2]] for b in bones])
        h0, t0 = J0[self.bh.numpy()], J0[self.bt.numpy()]
        self.L0 = torch.tensor(np.linalg.norm(t0 - h0, axis=1), dtype=dtype)
        self.R0 = torch.tensor(np.stack([frame_np(t - h) for h, t in zip(h0, t0)]), dtype=dtype)
        self.d0 = self.R0[:, :, 0]
        self.h0 = torch.tensor(h0, dtype=dtype)
        self.lists = {}
        for key in ("body", "carve", "post", "eyes"):
            self.lists[key] = self._attach(getattr(model, key))
        # head-attached joints in the head frame
        hb = self.bnames.index("head")
        self.head_b = hb
        Hc = self.R0[hb]
        o = self.h0[hb]
        self.head_local = {n: (torch.tensor(model.J[n], dtype=dtype) - o) @ Hc for n in HEAD_ATTACHED if n in self.ix}

    def _attach(self, prims):
        out = dict(E=[], C=[])
        for p in prims:
            b = self.bnames.index(p.bone)
            R0, h0 = self.R0[b].numpy(), self.h0[b].numpy()
            g = GROUPS.index(group_of(p))
            if p.tag.startswith("eyeball") or p.tag in EYE_PARTS:
                g = -1 - g  # uniform: position follows the group's scales, shape only the mean scale
            if p.kind == "ellipsoid":
                out["E"].append((b, g, (p.c - h0) @ R0, R0.T @ p.R, p.r, p.k, p.tag))
            else:
                out["C"].append((b, g, (p.a - h0) @ R0, (p.b - h0) @ R0, p.ra, p.rb, p.k, p.tag))
        T = lambda x: torch.tensor(np.array(x, dtype=float), dtype=self.dt)
        E, C = out["E"], out["C"]
        res = dict(prims=prims)
        if E:
            res["E"] = dict(b=torch.tensor([e[0] for e in E]), g=torch.tensor([e[1] for e in E]), q=T([e[2] for e in E]),
                            A=T([e[3] for e in E]), r=T([e[4] for e in E]), k=T([e[5] for e in E]), tag=[e[6] for e in E])
        if C:
            res["C"] = dict(b=torch.tensor([c[0] for c in C]), g=torch.tensor([c[1] for c in C]), a=T([c[2] for c in C]),
                            bb=T([c[3] for c in C]), ra=T([c[4] for c in C]), rb=T([c[5] for c in C]),
                            k=T([c[6] for c in C]), tag=[c[7] for c in C])
        return res

    # ---- posing ----------------------------------------------------------------------------------------------
    def joints(self, J):
        """Replace head-attached joints by their rigid position in the (posed, scaled) head frame."""
        Rb, L, _ = self.bone_frames(J)
        hb = self.head_b
        o = J[self.bh[hb]]
        S = torch.cat([(L[hb] / self.L0[hb])[None], self.head_S[1:]])
        out = J.clone()
        for n, q in self.head_local.items():
            out[self.ix[n]] = o + Rb[hb] @ (q * S)
        return out

    def bone_frames(self, J):
        h, t = J[self.bh], J[self.bt]
        dv = t - h
        L = dv.norm(dim=-1)
        d = dv / L[:, None]
        Rb = rot_between(self.d0, d) @ self.R0
        return Rb, L, h

    def set_scales(self, logs):
        """logs: (len(GROUPS), 2) log-scales (lateral, up)."""
        self.S = torch.exp(LOG_SCALE_MAX * torch.tanh(logs / LOG_SCALE_MAX))
        self.head_S = torch.cat([torch.ones(1, dtype=self.dt), self.S[GROUPS.index("head")]])

    def prims(self, J, key="body"):
        """Posed primitive parameters: dict E: c, R, r, k ; C: a, b, ra, rb, k."""
        Rb, L, h = self.bone_frames(J)
        hb = self.head_b
        ratio = L / self.L0
        out = {}
        P = self.lists[key]
        if "E" in P:
            E = P["E"]
            b, g = E["b"], E["g"]
            S = self._S(b, g, ratio)
            qs = E["q"] * S
            c = h[b] + (Rb[b] @ qs[..., None])[..., 0]
            SA = S[..., None] * E["A"]
            r = E["r"] * SA.norm(dim=-2)
            R = Rb[b] @ gram_schmidt(SA)
            uni = g < 0
            if uni.any():  # eye parts keep their shape: rigid rotation, mean scale of their group
                s_u = S[:, 1:].prod(-1).sqrt()[:, None]
                r = torch.where(uni[:, None], E["r"] * s_u, r)
                R = torch.where(uni[:, None, None], Rb[b] @ E["A"], R)
            out["E"] = dict(c=c, R=R, r=r, k=E["k"], tag=E["tag"])
        if "C" in P:
            C = P["C"]
            b, g = C["b"], C["g"]
            S = self._S(b, g, ratio)
            a = h[b] + (Rb[b] @ (C["a"] * S)[..., None])[..., 0]
            bb = h[b] + (Rb[b] @ (C["bb"] * S)[..., None])[..., 0]
            th = S[:, 1:].prod(-1).sqrt()
            out["C"] = dict(a=a, b=bb, ra=C["ra"] * th, rb=C["rb"] * th, k=C["k"], tag=C["tag"])
        return out

    def _S(self, b, g, ratio):
        gi = torch.where(g < 0, -1 - g, g)
        lat_up = self.S[gi]
        along = ratio[b][:, None]
        head = b == self.head_b
        along = torch.where(head[:, None], torch.ones_like(along) * ratio[self.head_b], along)
        return torch.cat([along, lat_up], -1)


# ---- signed distances in torch --------------------------------------------------------------------------------
def sd_ellipsoids(p, c, R, r):
    """p (N,3); c (M,3); R (M,3,3) columns = axes; r (M,3) -> (N,M)."""
    q = torch.einsum("nmk,mkj->nmj", p[:, None, :] - c[None], R)
    k0 = (q / r).norm(dim=-1)
    k1 = (q / (r * r)).norm(dim=-1)
    return k0 * (k0 - 1.0) / k1.clamp_min(1e-9)


def sd_round_cones(p, a, b, r1, r2):
    ba = b - a
    l2 = (ba * ba).sum(-1)
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = p[:, None, :] - a[None]
    y = (pa * ba).sum(-1)
    z = y - l2
    xv = pa * l2[:, None] - y[..., None] * ba[None]
    x2 = (xv * xv).sum(-1)
    y2 = y * y * l2
    z2 = z * z * l2
    k = torch.sign(rr) * rr * rr * x2
    out = ((x2 * a2 * il2).clamp_min(1e-18).sqrt() + y * rr) * il2 - r1
    m1 = torch.sign(z) * a2 * z2 > k
    m2 = torch.sign(y) * a2 * y2 < k
    out = torch.where(m1, (x2 + z2).clamp_min(1e-18).sqrt() * il2 - r2, out)
    out = torch.where(m2 & ~m1, (x2 + y2).clamp_min(1e-18).sqrt() * il2 - r1, out)
    return out


def field(p, P, k):
    """Soft union (log-sum-exp, blend radius k) of posed primitives at points p (N,3)."""
    ds = []
    if "E" in P:
        ds.append(sd_ellipsoids(p, P["E"]["c"], P["E"]["R"], P["E"]["r"]))
    if "C" in P:
        ds.append(sd_round_cones(p, P["C"]["a"], P["C"]["b"], P["C"]["ra"], P["C"]["rb"]))
    d = torch.cat(ds, 1)
    return -k * torch.logsumexp(-d / k, dim=1)

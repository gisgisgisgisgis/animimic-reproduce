"""Fit a self-built model (selfmesh.py) to the first frame of a sequence: joints, part widths and a similarity
transform into the sequence's world frame (camera.json), so the mesh looks like the animal in the video.

Evidence (frame 0 only): the silhouette (reference_mask.png), the VGGT depth (depth.npz, up to scale and shift) and
hand-placed keypoints (keypoints/<seq>.json). Rendering is differentiable: rays through random pixels, the soft
union of the primitives (log-sum-exp) sampled along each ray; coverage = sigmoid(-closest distance / eps), depth =
first-hit by compositing. Priors: left/right limb bones equally long, girdles (scapula, shoulder, hip) mirror-
symmetric in the body frame, spine near the body plane, part scales and bone lengths near the recipe, a smooth tail.

  python scripts/selfmesh/fit_selfmesh.py --species puppy --seq data/paper_dog_h2_fov \
      --keypoints scripts/selfmesh/keypoints/paper_dog_h2_fov.json --out outputs/selfmesh/puppy_fit
Writes <out>.json (joints in model space, scales, transform) and <out>_overlay.png.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from animamimic.camera import Camera  # noqa: E402
from selfmesh import ART, SPECIES, Model  # noqa: E402
from transport import GROUPS, HEAD_ATTACHED, Rig, field  # noqa: E402

DT = torch.float64
B_AXES = torch.tensor([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]], dtype=DT)  # model (x fwd, y left, z up) -> world (y up)
PAIRED_GIRDLE = ["scapTop", "shoulder", "hip"]
LIMB_BONES = ["scapula", "humerus", "radius", "metacarpus", "fpaw", "femur", "tibia", "metatarsus", "hpaw", "ear"]
SPINE = ["tailBase", "lumbosacral", "lumbarMid", "thoraxRear", "chestMid", "neckBase"]


def axis_angle(w):
    th = w.norm().clamp_min(1e-12)
    k = w / th
    K = torch.zeros(3, 3, dtype=DT)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, dtype=DT) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


class Fitter:
    def __init__(self, species, seq, kp_path, res=256, standing=False, planted=None, upright=None):
        self.model0 = Model(SPECIES[species], ART[species])
        # feet on the ground plane and legs whose lower bones are near vertical; standing = all four of each
        self.planted = list(planted) if planted is not None else (["ftoeL", "ftoeR", "htoeL", "htoeR"] if standing else [])
        self.upright = list(upright) if upright is not None else (["fL", "fR", "hL", "hR"] if standing else [])
        J0 = self.model0.J
        self.unit = float(J0["occiput"][2] - J0["ftoeL"][2]) * 0.1  # a tenth of the head height above ground
        self.ground_z = float(np.mean([J0[n][2] for n in ("ftoeL", "ftoeR", "htoeL", "htoeR")]))
        self.rig = Rig(self.model0, DT)
        seq = Path(seq)
        self.cam = Camera.from_json(seq / "camera.json")
        self.cam.R, self.cam.T = self.cam.R.to(DT), self.cam.T.to(DT)
        S = self.cam.image_size
        m = Image.open(seq / "reference_mask.png").convert("L").resize((S, S), Image.BILINEAR)
        self.mask_full = torch.tensor(np.asarray(m) / 255.0, dtype=DT)
        self.depth_full = torch.tensor(np.load(seq / "depth.npz")["depth"][0], dtype=DT)
        if self.depth_full.shape[0] != S:
            self.depth_full = F.interpolate(self.depth_full[None, None], size=(S, S), mode="bilinear")[0, 0]
        kp = json.load(open(kp_path))
        sc = S / kp.get("image_size", S)
        self.kp_names = list(kp["points"])
        self.kp = torch.tensor([kp["points"][n] for n in self.kp_names], dtype=DT) * sc
        self.kp_w = torch.tensor([kp.get("weights", {}).get(n, 1.0) for n in self.kp_names], dtype=DT)
        ij = self.kp.round().long().clamp(0, S - 1)
        self.kp_depth = self.depth_full[ij[:, 1], ij[:, 0]]  # VGGT depth at the keypoints (for the init's yaw)
        self.res = res
        self.w_init_depth = 0.0
        self.w_keep_width = 0.0
        # pixel grid (centres) at `res`
        ys, xs = torch.meshgrid(torch.arange(res, dtype=DT), torch.arange(res, dtype=DT), indexing="ij")
        self.px = torch.stack([(xs.ravel() + 0.5) * S / res, (ys.ravel() + 0.5) * S / res], 1)
        mk = F.interpolate(self.mask_full[None, None], size=(res, res), mode="area")[0, 0].ravel()
        self.mask = mk
        self.depth = F.interpolate(self.depth_full[None, None], size=(res, res), mode="bilinear")[0, 0].ravel()
        inside = mk > 0.5
        dil = F.max_pool2d(mk.view(1, 1, res, res), 2 * (res // 16) + 1, 1, res // 16).ravel() > 0.01
        self.idx_in = torch.nonzero(inside).ravel()
        self.idx_band = torch.nonzero(dil & ~inside).ravel()
        self.idx_out = torch.nonzero(~dil).ravel()
        n = len(self.rig.names)
        self.dJ = torch.zeros(n, 3, dtype=DT, requires_grad=True)
        self.logs = torch.zeros(len(GROUPS), 2, dtype=DT, requires_grad=True)
        self.w = torch.zeros(3, dtype=DT, requires_grad=True)
        self.t = torch.zeros(3, dtype=DT, requires_grad=True)
        self.ls = torch.zeros(1, dtype=DT, requires_grad=True)
        self.free = torch.ones(n, 1, dtype=DT)
        for nme in HEAD_ATTACHED:
            if nme in self.rig.ix:
                self.free[self.rig.ix[nme]] = 0

    # ---- model -> world -------------------------------------------------------------------------------------------
    def Rg(self):
        return axis_angle(self.w + 1e-9) @ B_AXES

    def to_world(self, X):
        return torch.exp(self.ls) * X @ self.Rg().T + self.t

    def to_model(self, Xw):
        return (Xw - self.t) @ self.Rg() / torch.exp(self.ls)

    def joints(self):
        self.rig.set_scales(self.logs)
        return self.rig.joints(self.rig.J0 + self.dJ * self.free)

    # ---- init: rotation search on keypoints ---------------------------------------------------------------------
    def init_pose(self, steps=250):
        J = self.joints().detach()
        Jk = torch.stack([J[self.rig.ix[n]] for n in self.kp_names])
        best = None
        center = J.mean(0)
        for yaw in range(0, 360, 20):
            for pitch in (-20, 0, 20):
                for roll in (-15, 0, 15):
                    w0 = torch.tensor(Rot_yxz(yaw, pitch, roll), dtype=DT)
                    w = w0.clone().requires_grad_(True)
                    ls = torch.tensor([math.log(2.5)], dtype=DT, requires_grad=True)
                    t = torch.zeros(3, dtype=DT, requires_grad=True)
                    opt = torch.optim.Adam([w, ls, t], lr=0.05)
                    for _ in range(steps):
                        R = axis_angle(w + 1e-9) @ B_AXES
                        Xw = torch.exp(ls) * (Jk - center) @ R.T + t
                        px, z = self.cam.project(Xw)
                        loss = (((px - self.kp) / self.cam.image_size).pow(2).sum(1) * self.kp_w).mean() + \
                            1e-3 * torch.relu(0.3 - z).sum() + self.w_init_depth * (1 - pearson(z, self.kp_depth))
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    if best is None or loss.item() < best[0]:
                        best = (loss.item(), w.detach(), ls.detach(), t.detach(), (yaw, pitch, roll))
        loss, w, ls, t, ang = best
        with torch.no_grad():
            self.w.copy_(w)
            self.ls.copy_(ls)
            self.t.copy_(t - torch.exp(ls) * center @ (axis_angle(w + 1e-9) @ B_AXES).T)
        print(f"init: yaw/pitch/roll {ang}, keypoint rms {math.sqrt(loss) * self.cam.image_size:.1f} px, "
              f"scale {math.exp(ls.item()):.3f}", flush=True)

    # ---- rendering ----------------------------------------------------------------------------------------------
    def rays(self, idx):
        S = self.cam.image_size
        s = 1.0 / math.tan(math.radians(self.cam.fov_deg) / 2)
        ndc = 1.0 - 2.0 * self.px[idx] / S
        dv = torch.cat([ndc / s, torch.ones(len(idx), 1, dtype=DT)], 1)
        C = -self.cam.T @ self.cam.R.T
        return C, dv @ self.cam.R.T  # world origin, world directions (view z = 1 per unit)

    def render(self, idx, P, K=48, eps=None, kblend=None):
        J = self._J
        Jw = self.to_world(J)
        c = Jw.mean(0)
        rad = (Jw - c).norm(dim=1).max() + 0.15 * torch.exp(self.ls)
        zc = (c @ self.cam.R + self.cam.T)[2]
        C, D = self.rays(idx)
        t0, t1 = (zc - rad).detach(), (zc + rad).detach()
        u = (torch.arange(K, dtype=DT) + torch.rand(len(idx), K, dtype=DT)) / K
        tt = t0 + (t1 - t0) * u
        Pw = C + tt[..., None] * D[:, None, :]
        Pm = self.to_model(Pw.reshape(-1, 3))
        d = field(Pm, P, kblend).view(len(idx), K) * torch.exp(self.ls)
        beta = eps
        dmin = -beta * torch.logsumexp(-d / beta, dim=1)
        alpha = torch.sigmoid(-dmin / eps)
        sig = torch.sigmoid(-d / eps)
        Tr = torch.cumprod(torch.cat([torch.ones(len(idx), 1, dtype=DT), 1 - sig[:, :-1]], 1), 1)
        w = Tr * sig
        depth = (w * tt).sum(1) / w.sum(1).clamp_min(1e-6)
        return alpha, depth

    # ---- losses -------------------------------------------------------------------------------------------------
    def losses(self, n_rays, eps_model, kblend, w_depth):
        J = self.joints()
        self._J = J
        P = self.rig.prims(J, "body")
        Pe = self.rig.prims(J, "eyes")
        for key in ("E",):
            for f in ("c", "R", "r", "k"):
                P[key][f] = torch.cat([P[key][f], Pe[key][f]])
        sel = torch.cat([self.idx_in[torch.randint(len(self.idx_in), (n_rays // 2,))],
                         self.idx_band[torch.randint(len(self.idx_band), (n_rays // 3,))],
                         self.idx_out[torch.randint(len(self.idx_out), (n_rays - n_rays // 2 - n_rays // 3,))]])
        eps = eps_model * torch.exp(self.ls).detach()
        alpha, depth = self.render(sel, P, eps=eps, kblend=kblend)
        tgt = self.mask[sel]
        L = {}
        L["sil"] = F.binary_cross_entropy(alpha.clamp(1e-5, 1 - 1e-5), tgt)
        inter = (alpha * tgt).sum()
        L["iou"] = 1 - inter / (alpha.sum() + tgt.sum() - inter)
        Jw = self.to_world(J)
        px, _ = self.cam.project(torch.stack([Jw[self.rig.ix[n]] for n in self.kp_names]))
        r = (px - self.kp) / self.cam.image_size
        L["kp"] = (F.smooth_l1_loss(r * 50, torch.zeros_like(r), reduction="none").sum(1) * self.kp_w).mean() / 50
        if w_depth > 0:
            m = (tgt > 0.9) & (alpha > 0.5)
            if m.sum() > 50:
                Dv, dr = self.depth[sel][m], depth[m]
                A = torch.stack([Dv, torch.ones_like(Dv)], 1)
                ab = torch.linalg.lstsq(A, dr.detach()[:, None]).solution[:, 0]
                if ab[0] > 0:
                    L["depth"] = (dr - A @ ab).abs().mean() / (dr.detach().std() + 1e-6)
                # sign-aware: the affine term above is dropped when the depth order is reversed (a side view turned
                # the wrong way), this one still pushes it back
                L["depth_corr"] = 1 - pearson(dr, Dv)
        L.update(self.priors(J))
        return L

    def priors(self, J):
        ix = self.rig.ix
        L = {}
        Rb, Lb, _ = self.rig.bone_frames(J)
        names = self.rig.bnames
        sym = []
        for b in LIMB_BONES:
            for i, n in enumerate(names):
                if n.startswith(b) and n.endswith("L") and n[:-1] + "R" in names:
                    j = names.index(n[:-1] + "R")
                    sym.append(torch.log(Lb[i] / Lb[j]) ** 2)
        L["sym_len"] = torch.stack(sym).mean()
        L["len"] = (torch.log(Lb / self.rig.L0) ** 2).mean()
        g = []
        for n in PAIRED_GIRDLE:
            a, b = J[ix[n + "L"]], J[ix[n + "R"]]
            g.append((a[0] - b[0]) ** 2 + (a[2] - b[2]) ** 2 + (a[1] + b[1]) ** 2)
        L["girdle"] = torch.stack(g).mean() / 0.01 ** 2 * 1e-2
        L["spine_plane"] = torch.stack([J[ix[n]][1] ** 2 for n in SPINE]).mean() / 0.01 ** 2 * 1e-2
        L["scales"] = (torch.log(self.rig.S) ** 2).mean()
        if self.w_keep_width > 0:  # a side view cannot see width: torso, neck and head no narrower than the recipe
            lat = torch.log(self.rig.S[[GROUPS.index(g) for g in ("torso", "neck", "head")], 0])
            L["keep_width"] = (torch.relu(-lat) ** 2).mean()
        hl = torch.log(self.rig.S[GROUPS.index("head")])
        L["head_aspect"] = (hl[0] - hl[1]) ** 2
        tails = [n for n in ix if n.startswith("tail") and n[4:].isdigit()]
        tails.sort(key=lambda s: int(s[4:]))
        T = torch.stack([J[ix[n]] for n in tails])
        L["tail_smooth"] = ((T[2:] - 2 * T[1:-1] + T[:-2]) ** 2).sum(1).mean() / 0.01 ** 2 * 1e-2
        # legs fold the anatomical way: elbow behind the shoulder, knee in front of the hip, hock behind the knee,
        # carpus not behind the elbow; legs stay near their parasagittal plane (model x forward, z up)
        x = lambda n: J[ix[n]][0]
        u = self.unit
        fold = []
        for sd in "LR":
            fold += [torch.relu(x("elbow" + sd) - x("shoulder" + sd) + 0.2 * u), torch.relu(x("hip" + sd) - x("knee" + sd)),
                     torch.relu(x("hock" + sd) - x("knee" + sd) + 0.2 * u), torch.relu(x("elbow" + sd) - x("wrist" + sd) - 0.6 * u)]
        L["fold"] = (torch.stack(fold) ** 2).mean() / u ** 2
        lat = []
        for sd in "LR":
            for a, chain in (("shoulder", ("elbow", "wrist", "mcp", "ftoe")), ("hip", ("knee", "hock", "mtp", "htoe"))):
                for n in chain:
                    lat.append((J[ix[n + sd]][1] - J[ix[a + sd]][1]) ** 2)
        L["leg_plane"] = torch.stack(lat).mean() / u ** 2
        if self.planted:  # planted feet on one ground plane (model z = template ground)
            feet = torch.stack([J[ix[n]][2] for n in self.planted])
            L["ground"] = ((feet - self.ground_z) ** 2).mean() / u ** 2
        if self.upright:  # lower leg bones near vertical (fore: forearm and cannon; hind: cannon)
            vert = []
            for leg in self.upright:
                sd = leg[1]
                pairs = (("elbow", "wrist"), ("wrist", "mcp")) if leg[0] == "f" else (("hock", "mtp"),)
                for a, b in pairs:
                    dv = J[ix[b + sd]] - J[ix[a + sd]]
                    vert.append(1 - (-dv[2] / dv.norm().clamp_min(1e-9)))
            L["upright"] = torch.stack(vert).mean()
        return L

    def fit(self, iters=500, n_rays=2400, log_every=50):
        W = dict(sil=1.0, iou=1.0, kp=30.0, depth=0.3, depth_corr=0.3, keep_width=self.w_keep_width, sym_len=5.0, len=0.1, girdle=1.0, spine_plane=0.3,
                 scales=0.1, head_aspect=1.0, tail_smooth=0.5, fold=1.0, leg_plane=0.3, ground=1.0, upright=0.5)
        opt = torch.optim.Adam([dict(params=[self.dJ], lr=2e-3), dict(params=[self.logs], lr=1e-2),
                                dict(params=[self.w, self.t, self.ls], lr=3e-3)])
        t_start = time.time()
        for it in range(iters):
            f = it / max(iters - 1, 1)
            eps_m = 0.004 * (1 - f) + 0.0012 * f
            kblend = 0.004 * (1 - f) + 0.002 * f
            L = self.losses(n_rays, eps_m, kblend, w_depth=1.0 if it > iters // 5 else 0.0)
            loss = sum(W[k] * v for k, v in L.items())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % log_every == 0 or it == iters - 1:
                print(f"it {it:4d} {time.time() - t_start:6.0f}s loss {loss.item():.4f} " +
                      " ".join(f"{k} {v.item():.4f}" for k, v in L.items()), flush=True)

    @torch.no_grad()
    def evaluate(self, res=256, K=96):
        """Silhouette IoU against the mask at `res` (all pixels, sharp edge)."""
        J = self.joints()
        self._J = J
        P = self.rig.prims(J, "body")
        Pe = self.rig.prims(J, "eyes")
        for f in ("c", "R", "r", "k"):
            P["E"][f] = torch.cat([P["E"][f], Pe["E"][f]])
        old = self.res
        alphas = []
        idx_all = torch.arange(len(self.px))
        for chunk in idx_all.split(4096):
            a, _ = self.render(chunk, P, K=K, eps=0.0008 * torch.exp(self.ls), kblend=0.002)
            alphas.append(a)
        A = torch.cat(alphas).view(old, old)
        M = self.mask.view(old, old)
        a, m = A > 0.5, M > 0.5
        return (a & m).sum().item() / (a | m).sum().item(), A

    def save(self, out):
        J = self.joints().detach()
        d = dict(joints={n: J[i].tolist() for i, n in enumerate(self.rig.names)},
                 log_scales={g: self.logs[i].tolist() for i, g in enumerate(GROUPS)},
                 transform=dict(R=self.Rg().detach().tolist(), t=self.t.detach().tolist(),
                                s=float(torch.exp(self.ls).item())))
        json.dump(d, open(f"{out}.json", "w"), indent=1)


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12)


def Rot_yxz(yaw, pitch, roll):
    """Axis-angle of world-yaw (about y) * pitch (about x) * roll (about z), degrees."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler("YXZ", [yaw, pitch, roll], degrees=True).as_rotvec()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="puppy")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--keypoints", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--rays", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--standing", action="store_true", help="all four feet on the ground in frame 0")
    ap.add_argument("--planted", default=None, help="comma list of toes on the ground in frame 0 (e.g. ftoeR,htoeR,htoeL)")
    ap.add_argument("--upright", default=None, help="comma list of legs with near-vertical lower bones (fL,fR,hL,hR)")
    ap.add_argument("--keep_width", type=float, default=0.0,
                    help="weight of a one-sided prior keeping torso/neck/head at least as wide as the recipe (side views)")
    ap.add_argument("--init_depth", type=float, default=0.0,
                    help="weight of the keypoints' depth order (VGGT) in the initial rotation search; 0 = keypoints only")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    split = lambda x: None if x is None else [v for v in x.split(",") if v]
    f = Fitter(a.species, a.seq, a.keypoints, standing=a.standing, planted=split(a.planted), upright=split(a.upright))
    f.w_init_depth = a.init_depth
    f.w_keep_width = a.keep_width
    f.init_pose()
    iou0, _ = f.evaluate(res=128, K=64)
    print(f"IoU after init {iou0:.3f}", flush=True)
    f.fit(a.iters, a.rays)
    iou, A = f.evaluate()
    print(f"silhouette IoU (256 px) {iou:.4f}", flush=True)
    f.save(a.out)
    M = f.mask.view(f.res, f.res).numpy()
    ov = np.stack([M, (A.numpy() > 0.5) * 1.0, M * 0], -1)
    Image.fromarray((ov * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST).save(f"{a.out}_overlay.png")


if __name__ == "__main__":
    main()

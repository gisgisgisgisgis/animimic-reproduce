"""Best-of-N score that asks the whole clip, not one frame: can this rest mesh, moved rigidly and smoothly, explain every
frame? CLIP is left out (it gave the same mesh .469 and .047 on two runs).

For each candidate (made from frame k):
  1 pose in frame k   grid of yaw x elevation, depth and position from the mask's box, best two by 2D chamfer, refined
  2 lift              the tracks visible in frame k go onto the front-most surface points under them
  3 all frames        one rigid pose per frame (start: frame k's, moved with the mask), fitted to every mask (2D chamfer:
                      points inside the mask, mask covered by points) and to the lifted tracks (trimmed: the 30% worst
                      per frame are dropped, legs swing), with a smoothness term on the poses
  4 scores            sil_all   silhouette IoU of the fitted poses, mean over the usable frames (mesh_score.USABLE)
                      track_px  trimmed track error, in pixels of the 384 px frame
                      depth_rho Spearman correlation of the lifted tracks' depth with VGGT's, mean over frames
  total = 0.35 sil_all + 0.25 legs + 0.15 track + 0.10 depth + 0.15 clean   (legs and clean as mesh_score.py)
Weights and ranges were fixed before any candidate was scored.

  python scripts/davis/allframe_score.py <animal>        -> outputs/davis/best_of_n/<animal>/allframe.json, pick_allframe.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/davis")]
from mesh_score import usable  # noqa: E402

S = 128  # working resolution
FOV = 46.0
FOC = S / 2 / math.tan(math.radians(FOV) / 2)


def rot(w):
    """Axis-angle (..., 3) -> (..., 3, 3)."""
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = w / th
    K = torch.zeros(*w.shape[:-1], 3, 3, device=w.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    th = th[..., None]
    return torch.eye(3, device=w.device) + th.sin() * K + (1 - th.cos()) * K @ K


def base_rot(yaw, elev):
    a, e = math.radians(yaw), math.radians(elev)
    Ry = torch.tensor([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = torch.tensor([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
    return (Rx @ Ry).float()


def project(X):
    """Camera space (x right, y up, z forward) -> pixels (u right, v down) and depth."""
    z = X[..., 2].clamp_min(1e-3)
    return torch.stack([S / 2 + FOC * X[..., 0] / z, S / 2 - FOC * X[..., 1] / z], -1), z


class Clip:
    def __init__(self, a, dev):
        seq = ROOT / f"data/davis_bon_{a}"
        m = [np.asarray(Image.open(p).convert("L").resize((S, S), Image.BILINEAR)) > 127 for p in sorted((seq / "masks").glob("*.png"))]
        self.mask = torch.from_numpy(np.stack(m)).to(dev)
        self.T = len(m)
        dist = np.stack([ndimage.distance_transform_edt(~x) for x in m])
        self.dist = torch.from_numpy(dist).float().to(dev)[:, None]  # (T, 1, S, S) pixels to the mask
        rng = np.random.default_rng(0)
        self.inside = torch.stack([torch.from_numpy(np.argwhere(x)[rng.choice(int(x.sum()), 800)][:, ::-1].copy()).float() + 0.5
                                   for x in m]).to(dev)  # (T, 800, 2) xy samples of the mask
        tr = np.load(seq / "tracks.npz")
        src = json.load(open(seq / "camera.json"))["image_size"]
        self.xy = torch.from_numpy(tr["xy"]).float().to(dev) * S / src
        self.vis = torch.from_numpy(tr["visible"]).bool().to(dev)
        self.depth = np.load(seq / "depth.npz")["depth"]
        self.dsrc = src
        self.frames = usable(a)

    def box(self, t):
        ys, xs = np.nonzero(self.mask[t].cpu().numpy())
        return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1


def chamfer(uv, c, t):
    """uv (B, N, 2) projected points of frames t (B,). Outside: mean distance to the mask. Cover: mask samples to points."""
    g = uv / S * 2 - 1
    out = F.grid_sample(c.dist[t], g[:, None], align_corners=False, padding_mode="border")[:, 0, 0].mean(1)
    cover = torch.cdist(c.inside[t], uv).amin(2).mean(1)
    return out + cover


def place(P, R, c, t):
    """Translation that puts the rotated points' box on frame t's mask box."""
    x0, x1, y0, y1 = c.box(t)
    Q = P @ R.T
    w, h = (Q[:, 0].max() - Q[:, 0].min()).item(), (Q[:, 1].max() - Q[:, 1].min()).item()
    z = FOC * float(max(w / max(x1 - x0, 1), h / max(y1 - y0, 1)))
    cx, cy = (x0 + x1) / 2 - S / 2, (y0 + y1) / 2 - S / 2
    mid = (Q.max(0).values + Q.min(0).values) / 2
    return torch.tensor([cx * z / FOC - mid[0].item(), -cy * z / FOC - mid[1].item(), z], dtype=torch.float32, device=P.device)


def fit_one(P, c, k, dev):
    best = []
    for yaw in range(0, 360, 10):
        for elev in (-10, 0, 10, 20):
            R = base_rot(yaw, elev).to(dev)
            tr = place(P, R, c, k)
            uv, _ = project(P @ R.T + tr)
            best.append((float(chamfer(uv[None], c, [k])), yaw, elev, R, tr))
    best.sort(key=lambda x: x[0])
    picks = [best[0]] + [b for b in best[1:] if min(abs(b[1] - best[0][1]) % 360, 360 - abs(b[1] - best[0][1]) % 360) > 60][:1]
    out = []
    for _, yaw, elev, R0, t0 in picks:
        w = torch.zeros(3, device=dev, requires_grad=True)
        tr = t0.clone().requires_grad_(True)
        opt = torch.optim.Adam([w, tr], lr=0.01)
        for _ in range(100):
            uv, _ = project(P @ (rot(w) @ R0).T + tr)
            loss = chamfer(uv[None], c, [k]).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        out.append((float(loss), (rot(w) @ R0).detach(), tr.detach()))
    return out


def lift(P, R, tr, c, k):
    uv, z = project(P @ R.T + tr)
    ids = torch.nonzero(c.vis[k])[:, 0]
    d = torch.cdist(c.xy[k, ids], uv)  # (n, N)
    near = d < 1.0
    zz = torch.where(near, z[None].expand_as(d), torch.full_like(d, 1e9))
    pick = zz.argmin(1)
    ok = near.any(1)
    return ids[ok], pick[ok]


def all_frames(P, R0, t0, c, k, ids, pick, dev, steps=400):
    T = c.T
    trans = torch.stack([place(P, R0, c, t) for t in range(T)])
    trans[:, 2] = t0[2] * trans[:, 2] / trans[k, 2]  # keep frame k's depth scale, move with the mask
    trans = trans + (t0 - trans[k])
    w = torch.zeros(T, 3, device=dev, requires_grad=True)
    tr = trans.clone().requires_grad_(True)
    opt = torch.optim.Adam([w, tr], lr=0.01)
    allt = list(range(T))
    vis = c.vis[:, ids]  # (T, n)
    for it in range(steps):
        R = rot(w) @ R0
        X = torch.einsum("tij,nj->tni", R, P) + tr[:, None]
        uv, _ = project(X)
        sil = chamfer(uv, c, allt).mean()
        e = (uv[:, pick] - c.xy[:, ids]).norm(dim=-1)  # (T, n)
        e = torch.where(vis, e, torch.full_like(e, float("nan")))
        q = torch.nanquantile(e, 0.7, dim=1, keepdim=True).detach()
        keep = vis & (e <= q)
        track = (e.nan_to_num(0) * keep).sum() / keep.sum().clamp_min(1)
        smooth = (w[2:] - 2 * w[1:-1] + w[:-2]).pow(2).sum(-1).mean() * 100 + \
                 ((tr[2:] - 2 * tr[1:-1] + tr[:-2]) / t0[2]).pow(2).sum(-1).mean() * 100
        loss = sil + 0.3 * track + smooth
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (rot(w) @ R0).detach(), tr.detach(), float(loss)


@torch.no_grad()
def measure(Pd, P, R, tr, c, ids, pick):
    T = c.T
    X = torch.einsum("tij,nj->tni", R, Pd) + tr[:, None]
    uv, _ = project(X)
    px = uv.round().long().clamp(0, S - 1)
    img = torch.zeros(T, S * S, device=P.device)
    img.scatter_(1, px[..., 1] * S + px[..., 0], 1.0)
    img = img.view(T, 1, S, S)
    img = -F.max_pool2d(-F.max_pool2d(img, 3, 1, 1), 3, 1, 1)[:, 0] > 0.5
    m = c.mask
    iou = ((img & m).sum((1, 2)).float() / (img | m).sum((1, 2)).float()).cpu().numpy()
    Xs = torch.einsum("tij,nj->tni", R, P[pick]) + tr[:, None]
    uv, z = project(Xs)
    e = (uv - c.xy[:, ids]).norm(dim=-1)
    vis = c.vis[:, ids]
    tpx, rho = [], []
    for t in range(T):
        et = e[t][vis[t]]
        if len(et) > 10:
            tpx.append(float(et.sort().values[: int(0.7 * len(et))].mean()) * 384 / S)
            q = (c.xy[t, ids][vis[t]] * c.dsrc / S).long().clamp(0, c.dsrc - 1).cpu().numpy()
            rho.append(spearmanr(z[t][vis[t]].cpu().numpy(), c.depth[t][q[:, 1], q[:, 0]]).correlation)
    return {"sil_all": float(iou[c.frames].mean()), "sil_min": float(iou[c.frames].min()), "track_px": float(np.mean(tpx)),
            "depth_rho": float(np.nanmean(rho)), "lifted": int(len(ids))}


def total(r):
    ramp = lambda x, lo, hi: float(np.clip((x - lo) / (hi - lo), 0, 1))  # noqa: E731
    parts = {"sil_all": ramp(r["sil_all"], 0.60, 0.90), "legs": max(0.0, ramp(r["leg_len"], 0.0, 0.35) - 0.25 * r["extra_legs"]),
             "track": ramp(r["track_px"], 15.0, 3.0), "depth": ramp(r["depth_rho"], 0.3, 0.9),
             "clean": 0.7 * (1 - ramp(math.log2(1 + max(r["genus"], 0)), 0, 8)) + 0.3 * (1 - ramp(r["self_intersect_pct"], 0, 1))}
    w = {"sil_all": 0.35, "legs": 0.25, "track": 0.15, "depth": 0.10, "clean": 0.15}
    return {"parts": {k: round(v, 3) for k, v in parts.items()}, "total": round(sum(w[k] * parts[k] for k in w), 4)}


def main():
    a = sys.argv[1]
    dev = torch.device("cuda")
    B = ROOT / f"outputs/davis/best_of_n/{a}"
    old = json.load(open(B / "scores.json"))
    c = Clip(a, dev)
    res = {}
    for name in sorted(old):
        k = int(name[1:3])
        tm = trimesh.load(B / name / "shape.obj", force="mesh")
        V = tm.vertices - tm.bounds.mean(0)
        tm.vertices = V / np.ptp(tm.bounds, 0).max()
        P = torch.from_numpy(np.asarray(trimesh.sample.sample_surface(tm, 4000, seed=0)[0])).float().to(dev)
        Pd = torch.from_numpy(np.asarray(trimesh.sample.sample_surface(tm, 60000, seed=1)[0])).float().to(dev)
        tries = []
        for _, R0, t0 in fit_one(P, c, k, dev):
            ids, pick = lift(P, R0, t0, c, k)
            R, tr, loss = all_frames(P, R0, t0, c, k, ids, pick, dev)
            tries.append((loss, R, tr, ids, pick))
        loss, R, tr, ids, pick = min(tries, key=lambda x: x[0])
        r = measure(Pd, P, R, tr, c, ids, pick)
        r |= {x: old[name][x] for x in ("leg_len", "extra_legs", "genus", "self_intersect_pct", "total")}
        r["old_total"] = r.pop("total")
        r |= total(r)
        res[name] = r
        print(name, {x: (round(v, 3) if isinstance(v, float) else v) for x, v in r.items() if x != "parts"}, flush=True)
    rank = sorted(res, key=lambda n: -res[n]["total"])
    json.dump(res, open(B / "allframe.json", "w"), indent=1)
    oldpick = json.load(open(B / "pick.json"))["name"]
    pick = {"name": rank[0], "frame": int(rank[0][1:3]), "seed": int(rank[0].split("_s")[1]), "candidates": len(rank),
            "total": res[rank[0]]["total"], "old_pick": oldpick, "old_pick_rank": rank.index(oldpick) + 1,
            "f00_s0_rank": rank.index("f00_s0") + 1 if "f00_s0" in rank else None, "top5": rank[:5]}
    json.dump(pick, open(B / "pick_allframe.json", "w"), indent=1)
    print(pick)


if __name__ == "__main__":
    main()

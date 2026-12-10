"""Reference-free scores of a rest mesh, cheap enough to run on every best-of-N candidate (about 10 s each).

There is no ground-truth 3D for DAVIS animals, so each score tests one way a single-image mesh goes wrong:

  1. silhouette   does it match the video? Best silhouette IoU over a grid of cameras (yaw, elevation, distance; scale
                  and position solved in closed form): `iou_own` against the mask of the frame the mesh was made from,
                  `iou_all` the mean over all usable frames of the clip (USABLE), so one odd frame does not win.
  2. legs         are there four separate legs? Sweep a horizontal plane upward and track the connected pieces of the
                  surface below it: each leg is a piece that starts at a foot and lives until it merges with another.
                  `leg_len` = life of the 4th-longest piece, as a share of the mesh height (fused or missing legs -> ~0),
                  `extra_legs` = legs beyond four (ghost legs). Trunk, tail and a hanging head are not counted.
  3. clip         does it look like the animal from every side, the unseen one included? CLIP ViT-L/14 zero-shot
                  probability of the right animal among 8 quadrupeds over 8 grey renders: mean and worst view.
  4. clean        can it be rigged and simulated? genus (handles / holes; 0 = clean) and self-intersecting faces.

total = 0.30 silhouette + 0.30 legs + 0.25 clip + 0.15 clean, each mapped to 0..1 with the fixed ranges in `total`.
The weights were set before any candidate was scored. S1+ARAP against the video is the held-out check, not part of this.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "davis"))

from animamimic.gltf_rig import MeshData  # noqa: E402
from mesh_quality import ANIMALS, DISTRACTORS, FONT, NAMES, integrity, views  # noqa: E402

# Frames in which the animal's head and body are not hidden by something else (checked by eye): from frame 14 on a tree
# cuts off the rhino's horn, then its snout, and TRELLIS.2 copies the cut. Hidden feet are left to the legs score.
USABLE = {"rhino": list(range(13))}


def usable(animal):
    return USABLE.get(animal, list(range(32)))


def load_masks(seq, size=128):
    """Every frame's mask, cropped to its bounding box and scaled (aspect kept) so the longer side fills `size`."""
    out = []
    for p in sorted((Path(seq) / "rgba").glob("*.png")):
        out.append(torch.from_numpy(np.asarray(Image.open(p).getchannel("A")) > 127).float())
    return torch.stack([boxed(m[None], size)[0] for m in out])


def boxed(m, size):
    """(B, H, W) soft masks -> each one's bounding box, centered in a size x size image with the longer side filled."""
    B, H, W = m.shape
    ys, xs = m.amax(2) > 0.5, m.amax(1) > 0.5
    first = lambda b: b.float().argmax(1).float()  # noqa: E731
    y0, y1 = first(ys), H - first(ys.flip(1))
    x0, x1 = first(xs), W - first(xs.flip(1))
    half = torch.maximum(y1 - y0, x1 - x0) / 2
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    g = (torch.arange(size, device=m.device) + 0.5) / size * 2 - 1
    gy = (cy[:, None] + half[:, None] * g) / H * 2 - 1
    gx = (cx[:, None] + half[:, None] * g) / W * 2 - 1
    grid = torch.stack([gx[:, None].expand(B, size, size), gy[:, :, None].expand(B, size, size)], -1)
    return (F.grid_sample(m[:, None], grid, align_corners=False)[:, 0] > 0.5).float()


def silhouettes(tm, device, size=128, n=120000):
    """Silhouettes of the mesh from a grid of perspective cameras, boxed like the masks."""
    pts = torch.from_numpy(np.asarray(trimesh.sample.sample_surface(tm, n, seed=0)[0])).float().to(device)
    c = (pts.amax(0) + pts.amin(0)) / 2
    pts = (pts - c) / (pts.amax(0) - pts.amin(0)).max()
    out = []
    R = 192
    for dist in (1.6, 2.4, 5.0):
        for elev in range(-10, 41, 10):
            e = math.radians(elev)
            sils = []
            for yaw in range(0, 360, 5):
                a = math.radians(yaw)
                x = math.cos(a) * pts[:, 0] + math.sin(a) * pts[:, 2]
                z = -math.sin(a) * pts[:, 0] + math.cos(a) * pts[:, 2]
                y = math.cos(e) * pts[:, 1] - math.sin(e) * z
                z = math.sin(e) * pts[:, 1] + math.cos(e) * z
                w = dist - z
                uv = torch.stack([x / w, -y / w], -1)
                lo, hi = uv.amin(0), uv.amax(0)
                px = (((uv - (lo + hi) / 2) / (hi - lo).max() + 0.5) * (R - 9) + 4).long()
                img = torch.zeros(R * R, device=device)
                img[px[:, 1] * R + px[:, 0]] = 1.0
                sils.append(img.view(R, R))
            s = torch.stack(sils)[:, None]
            s = -F.max_pool2d(-F.max_pool2d(s, 3, 1, 1), 3, 1, 1)  # close the gaps between the samples
            out.append(boxed(s[:, 0], size))
    return torch.cat(out)


def silhouette_scores(tm, masks, own, frames, device):
    s = silhouettes(tm, device, masks.shape[-1]).flatten(1)
    m = masks.to(device).flatten(1)
    inter = s @ m.T
    iou = (inter / (s.sum(1)[:, None] + m.sum(1)[None] - inter)).amax(0)
    return {"iou_own": round(float(iou[own]), 4), "iou_all": round(float(iou[frames].mean()), 4)}


def leg_pieces(tm, min_len=0.10, probe=0.08):
    """Merge tree of the surface swept upward (0-dimensional persistence of the height function). One row per piece that
    lives for at least min_len of the mesh height: (life, girth, birth height, x of its lowest point in 0..1). girth is
    the piece's surface area within `probe` above its lowest point, so it describes the foot (or tail tip) alone."""
    v, e = np.asarray(tm.vertices), np.asarray(tm.edges_unique)
    H = np.ptp(v[:, 1])
    y, x = (v[:, 1] - v[:, 1].min()) / H, (v[:, 0] - v[:, 0].min()) / np.ptp(v[:, 0])
    area = np.zeros(len(v))
    np.add.at(area, np.asarray(tm.faces).reshape(-1), np.repeat(tm.area_faces / 3, 3))
    area /= H ** 2
    top = np.maximum(y[e[:, 0]], y[e[:, 1]])
    parent, low, size, girth = np.arange(len(v)), np.arange(len(v)), area.copy(), np.full(len(v), np.nan)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pieces, longest = [], 0.0
    root0 = int(np.argmin(y))
    for k in np.argsort(top, kind="stable"):
        h = top[k]
        if h > 0.75:
            break
        a, b = find(e[k, 0]), find(e[k, 1])
        if a == b:
            continue
        if y[low[a]] > y[low[b]]:
            a, b = b, a  # b is the younger piece: it ends here
        for c in (a, b):
            if np.isnan(girth[c]) and h - y[low[c]] >= probe:
                girth[c] = size[c]
        if h - y[low[b]] >= min_len and y[low[b]] < 0.35:
            pieces.append((h - y[low[b]], girth[b], y[low[b]], x[low[b]]))
            longest = max(longest, h - y[low[b]])
        parent[b] = a
        size[a] += size[b]
    if pieces:  # the lowest foot never ends in the sweep; it is a leg as long as the longest other piece
        pieces.append((longest, girth[find(root0)], 0.0, x[root0]))
    return sorted(pieces, reverse=True)


def leg_scores(tm):
    """Legs = the pieces minus trunk, tail and hanging head: those sit at the front or back end of the body (outer 15 %)
    and are thin (girth under 0.55 of the median piece) or start well above the ground (over 18 % of the height)."""
    pieces = leg_pieces(tm)
    med = float(np.median([p[1] for p in pieces])) if pieces else 0.0
    legs = [p for p in pieces if not ((p[3] < 0.15 or p[3] > 0.85) and (p[1] < 0.55 * med or p[2] > 0.18))]
    return {"leg_len": round(float(legs[3][0]), 3) if len(legs) >= 4 else 0.0, "n_legs": len(legs),
            "extra_legs": max(0, len(legs) - 4), "pieces": [[round(float(x), 3) for x in p] for p in pieces]}


class Clip:
    def __init__(self, device):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
        self.proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        with torch.no_grad():
            t = self.proc(text=[f"a 3D model of a {d}" for d in DISTRACTORS], return_tensors="pt", padding=True).to(device)
            self.text = F.normalize(self.model.get_text_features(**t), dim=-1)

    def __call__(self, imgs, animal):
        with torch.no_grad():
            px = self.proc(images=[Image.fromarray(i) for i in imgs], return_tensors="pt").to(self.device)
            sim = F.normalize(self.model.get_image_features(**px), dim=-1) @ self.text.T
        p = (100.0 * sim).softmax(-1)[:, DISTRACTORS.index(ANIMALS[animal])]
        return {"clip_mean": round(float(p.mean()), 3), "clip_worst": round(float(p.min()), 3)}


def total(r):
    ramp = lambda x, lo, hi: float(np.clip((x - lo) / (hi - lo), 0, 1))  # noqa: E731
    parts = {"silhouette": 0.5 * ramp(r["iou_own"], 0.70, 0.95) + 0.5 * ramp(r["iou_all"], 0.70, 0.95),
             "legs": max(0.0, ramp(r["leg_len"], 0.0, 0.35) - 0.25 * r["extra_legs"]),
             "clip": 0.5 * r["clip_mean"] + 0.5 * r["clip_worst"],
             "clean": 0.7 * (1 - ramp(math.log2(1 + max(r["genus"], 0)), 0, 8)) + 0.3 * (1 - ramp(r["self_intersect_pct"], 0, 1))}
    w = {"silhouette": 0.30, "legs": 0.30, "clip": 0.25, "clean": 0.15}
    return {"parts": {k: round(v, 3) for k, v in parts.items()}, "total": round(sum(w[k] * parts[k] for k in w), 4)}


def score(tm, animal, own, masks, clip, device):
    """tm: welded Y-up mesh; own: index of the frame it was made from. Returns (scores, 8 grey renders)."""
    mesh = MeshData(torch.from_numpy(np.array(tm.vertices)).float(), torch.from_numpy(np.array(tm.faces)).long(),
                    torch.zeros(len(tm.vertices), 2), torch.ones(4, 4, 3))
    imgs = views(mesh, device)
    r = {**silhouette_scores(tm, masks, own, usable(animal), device), **leg_scores(tm), **clip(imgs, animal),
         **integrity(tm)}
    return {**r, **total(r)}, imgs

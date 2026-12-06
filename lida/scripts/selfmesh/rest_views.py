"""Rest-pose renders of sequences' baked meshes next to the video's frame 0: input view, +90 deg and -45 deg, plus
the frame-0 silhouette IoU of each.
  python scripts/selfmesh/rest_views.py --out outputs/selfmesh/puppy_rest_views.png \
      --seq data/paper_dog_h2_fov=混元 data/paper_dog_selfmesh=自建
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from animamimic.baked import load_baked_mesh  # noqa: E402
from animamimic.camera import Camera  # noqa: E402
from animamimic.render import RasterRenderer  # noqa: E402
from compare_with_paper import side_camera  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seq", nargs="+", required=True)
ap.add_argument("--size", type=int, default=384)
a = ap.parse_args()
S = a.size
font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 20)
rows = []
first = Path(a.seq[0].split("=")[0])
video = Image.open(first / "frame0.png").convert("RGB").resize((S, S))
mask = np.asarray(Image.open(first / "reference_mask.png").convert("L").resize((S, S))) > 127
for item in a.seq:
    path, label = item.split("=")
    seq = Path(path)
    mesh, src = load_baked_mesh(seq)
    cam = Camera.from_json(seq / "camera.json")
    cam.image_size = S
    tiles = []
    for c in (cam, side_camera(cam, 90.0), side_camera(cam, -45.0)):
        rgb, alpha = RasterRenderer(mesh, c, torch.device("cpu"), sigma=1e-6)(mesh.verts[None])
        tiles.append(rgb[0].clamp(0, 1).numpy())
        if c is cam:
            al = alpha[0].numpy() > 0.5
            iou = (al & mask).sum() / (al | mask).sum()
    row = Image.fromarray((np.concatenate([np.asarray(video) / 255.0] + tiles, 1) * 255).astype(np.uint8))
    ImageDraw.Draw(row).text((S + 8, 6), f"{label}  第 0 幀 IoU {iou:.3f}", fill=(200, 0, 0), font=font)
    rows.append(row)
    print(label, "frame-0 IoU", round(float(iou), 4))
sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
y = 0
for r in rows:
    sheet.paste(r, (0, y))
    y += r.height
sheet.save(a.out)

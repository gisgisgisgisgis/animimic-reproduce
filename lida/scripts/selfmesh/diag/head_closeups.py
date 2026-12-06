"""Head close-ups from compare.mp4 grids (panels: video | paper | ours | +90 | -45, each S px):
rows = chosen frames, columns = video, paper, then 'ours' of each run.
  .venv/bin/python head_closeups.py <out.png> <seq masks dir> <frames comma list> <label=compare.mp4> ...
The crop is the upper front part of the video mask's box (the animal faces left)."""
import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

out, mask_dir, frames = sys.argv[1], Path(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
runs = [a.split("=", 1) for a in sys.argv[4:]]
grids = {lab: imageio.mimread(p, memtest=False) for lab, p in runs}
first = next(iter(grids.values()))
S = first[0].shape[0]
n = len(sorted(mask_dir.glob("*.png")))
masks = [np.asarray(Image.open(f).convert("L").resize((S, S), Image.NEAREST)) > 127
         for f in sorted(mask_dir.glob("*.png"))]
font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 22)
NOPAPER = bool(os.environ.get("NOPAPER"))  # real video: panel 1 repeats the video, drop it
cols = ["影片"] + ([] if NOPAPER else ["論文結果"]) + [lab for lab, _ in runs]
C = 230
sheet = Image.new("RGB", (60 + C * len(cols), 34 + C * len(frames)), "white")
d = ImageDraw.Draw(sheet)
for k, c in enumerate(cols):
    d.text((60 + C * k + 8, 4), c, fill="black", font=font)
for r, t in enumerate(frames):
    ys, xs = np.nonzero(masks[t])
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = x1 - x0, y1 - y0
    side = int(max(0.55 * w, 0.5 * h))
    box = (int(x0 - 0.03 * w), int(y0 - 0.03 * h))
    if os.environ.get("FACING") == "right":  # animal faces right: take the upper right part of the box
        box = (int(x1 + 0.03 * w) - side, box[1])
    box = box + (box[0] + side, box[1] + side)
    d.text((8, 34 + C * r + C // 2 - 12), str(t), fill="red", font=font)
    tiles = [first[t][:, 0:S]] + ([] if NOPAPER else [first[t][:, S:2 * S]]) + [grids[lab][t][:, 2 * S:3 * S] for lab, _ in runs]
    for k, tile in enumerate(tiles):
        im = Image.fromarray(tile[..., :3]).crop(box).resize((C - 6, C - 6), Image.LANCZOS)
        sheet.paste(im, (60 + C * k + 3, 34 + C * r + 3))
sheet.save(out)
print("wrote", out, "frames", frames, "of", n)

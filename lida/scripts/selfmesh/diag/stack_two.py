"""Prior rig vs UniRig, one video per animal, from two compare_with_paper.py videos of the same sequence
(panels: video | paper | result | +90 | -45, the 32 frames looped twice).
Grid: columns = input video (+ the paper's result under it is not possible for other views, so the paper gets its
own column on the first row), prior, UniRig; rows = input view, +90 deg, -45 deg.
  .venv/bin/python stack_prior_unirig.py <out.mp4> <title> <prior compare.mp4> <label> <unirig compare.mp4> <label>"""
import os
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

out, title, pa, la, pb, lb = sys.argv[1:7]
S = 384
font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 22)
big = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 30)
A = list(imageio.get_reader(pa).iter_data())
B = list(imageio.get_reader(pb).iter_data())
T = len(A) // 2
w = A[0].shape[1] // 5


def panel(frame, k, text, color=(200, 0, 0)):
    im = Image.fromarray(frame[:, k * w:(k + 1) * w, :3]).resize((S, S), Image.LANCZOS)
    ImageDraw.Draw(im).text((10, 8), text, fill=color, font=font)
    return np.asarray(im)


def blank(text):
    im = Image.new("RGB", (S, S), "white")
    ImageDraw.Draw(im).text((S // 2, S // 2), text, fill=(60, 60, 60), font=big, anchor="mm")
    return np.asarray(im)


frames = []
for t in range(T):
    second = blank("（真實影片，沒有論文結果）") if os.environ.get("NOPAPER") else panel(A[t], 1, "論文結果", (0, 0, 0))
    rows = [np.concatenate([panel(A[t], 0, "影片", (0, 0, 0)), second,
                            panel(A[t], 2, f"{la}　輸入視角"), panel(B[t], 2, f"{lb}　輸入視角", (0, 0, 200))], 1)]
    for k, view in ((3, "+90°"), (4, "−45°")):
        rows.append(np.concatenate([blank(view), blank(""), panel(A[t], k, la), panel(B[t], k, lb, (0, 0, 200))], 1))
    img = Image.fromarray(np.concatenate(rows, 0))
    ImageDraw.Draw(img).text((10, img.height - 40), f"{title}　第 {t} 幀", fill=(90, 90, 90), font=font)
    frames.append(np.asarray(img))
imageio.mimsave(out, frames * 2, fps=8, macro_block_size=2, quality=8)
print("wrote", out, f"{len(frames) * 2} frames {frames[0].shape[1]}x{frames[0].shape[0]}")

"""Put the frames of scripts/real/blender_camel_demo.py into one video: side view and front-left view next to each other,
with a caption for each part.

  .venv/bin/python tests/prior_demo_video.py --frames outputs/real_camel_trellis2_prior/demo \
      --out outputs/real_camel_trellis2_prior/prior_demo
writes <out>.mp4 and <out>.png (one frame from each part, a quarter of the way in).
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CAPTION = {
    "chew": "反芻：下顎小幅開合，同時左右磨",
    "yawn": "張嘴（打哈欠／叫）：下顎 35°、上唇上掀、下唇垂、耳朵往後貼",
    "ears": "兩隻耳朵各自轉",
    "look": "轉頭：7 節頸椎一起側彎",
    "tail": "甩尾巴、駝峰跟著晃",
    "pace": "對側步：同一側的前後腳一起動；膝、腕、跗只往會彎的方向彎",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=480)
    args = ap.parse_args()
    d = Path(args.frames)
    seg = json.load(open(d / "segments.json"))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 26)
        small = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 20)
    except OSError:
        font = small = ImageFont.load_default()
    S = args.size
    frames, stills = [], []
    for name, f0, f1 in seg["segments"]:
        for f in range(f0, f1):
            canvas = Image.new("RGB", (2 * S, S + 84), "white")
            for k, view in enumerate(("side", "front")):
                im = Image.open(d / view / f"{f:04d}.png").convert("RGBA").resize((S, S), Image.LANCZOS)
                canvas.paste(im, (k * S, 84), im)
            draw = ImageDraw.Draw(canvas)
            draw.text((14, 14), CAPTION[name], fill=(150, 0, 0), font=font)
            draw.text((14, 50), "手綁骨架（49 關節），姿勢是手擺的（不是擬合結果）；左：側面，右：前左方", fill=(90, 90, 90), font=small)
            frames.append(np.asarray(canvas))
            if f == f0 + (f1 - f0) // 4:
                stills.append(np.asarray(canvas))
    imageio.mimsave(f"{args.out}.mp4", frames, fps=seg["fps"], quality=8, macro_block_size=1)
    imageio.imwrite(f"{args.out}.png", np.concatenate(stills, axis=0))
    print(f"wrote {args.out}.mp4 ({len(frames)} frames) and {args.out}.png")


if __name__ == "__main__":
    main()

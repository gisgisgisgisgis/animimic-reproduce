"""Side-by-side S1+ARAP of the same DAVIS clip from different frame-0 shapes (e.g. TRELLIS.2 from frame 0 only,
from all frames averaged, from all frames concatenated), cut from scripts/davis/compare.py videos.

Rows: input view, +90 deg, -45 deg. Columns: input video, then S1+ARAP of each variant.

  python scripts/davis/variant_video.py --out outputs/davis/variants/cows_seed0 \
      --variant 單格=outputs/davis/compare_t2_s1arap/cows_seed0.mp4 --variant 平均=outputs/davis/compare_t2mf_s1arap/cows_seed0.mp4
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", nargs="+", action="extend", required=True, help="name=compare_video.mp4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--col", type=int, default=2, help="S1+ARAP column in the compare videos")
    ap.add_argument("--fps", type=float, default=None)
    args = ap.parse_args()
    font = ImageFont.truetype(FONT, 22)
    vids, fps = [], None
    for spec in args.variant:
        name, path = spec.split("=", 1)
        r = imageio.get_reader(path)
        fps = fps or r.get_meta_data()["fps"]
        vids.append((name, [f for f in r.iter_data()]))
    T = min(len(v) for _, v in vids)
    side = vids[0][1][0].shape[0] // 3
    frames = []
    for k in range(T):
        cols = [vids[0][1][k][:, :side]]  # input video column (rows 1-3: input, white, white)
        for name, v in vids:
            col = v[k][:, args.col * side:(args.col + 1) * side].copy()
            im = Image.fromarray(col)
            d = ImageDraw.Draw(im)
            for r, view in enumerate(("輸入視角", "+90°", "−45°")):
                d.rectangle([0, r * side, side, r * side + 30], fill=(255, 255, 255))
                d.text((8, r * side + 2), f"{name}（{view}）", fill=(0, 0, 0), font=font)
            cols.append(np.asarray(im))
        frames.append(np.concatenate(cols, axis=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(f"{args.out}.mp4", frames, fps=args.fps or fps, macro_block_size=2, quality=8)
    imageio.imwrite(f"{args.out}.png", frames[T // 4][::2, ::2])
    print("wrote", f"{args.out}.mp4", frames[0].shape)


if __name__ == "__main__":
    main()

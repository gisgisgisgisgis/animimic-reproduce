"""One overview video of S1+ARAP for several DAVIS animals, cut from scripts/davis/compare.py videos.

Each row: input video | S1+ARAP at the input view | +90 deg | -45 deg. Clips are resampled to --fps so every
animal plays at its real speed (bear/elephant were sampled at 12 fps, cows/rhino at 24 fps).

  python scripts/davis/montage.py --out outputs/davis/overview_s1arap \
      --clip 熊=data/davis_bear:outputs/davis/compare_s1arap/bear_seed0.mp4 ...
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", nargs="+", required=True, help="name=seq_dir:compare_video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method_col", type=int, default=2, help="column of the method in the compare video")
    ap.add_argument("--cells", nargs="+", default=None, help="row,col tiles of the compare video to show (default: input "
                    "video, then the method column at its 3 views)")
    ap.add_argument("--tile", type=int, default=320)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()

    font = ImageFont.truetype(FONT, 26)
    n_out = int(args.fps * args.seconds)
    rows = []
    for spec in args.clip:
        name, rest = spec.split("=", 1)
        seq, video = rest.split(":", 1)
        fps = json.load(open(Path(seq) / "davis_crop.json"))["fps"]
        frames = [f for f in imageio.get_reader(video).iter_data()]
        frames = frames[: len(frames) // 2]  # compare videos loop the clip twice
        side = frames[0].shape[0] // 3
        cells = ([tuple(map(int, c.split(","))) for c in args.cells] if args.cells else
                 [(0, 0), (0, args.method_col), (1, args.method_col), (2, args.method_col)])
        clip = []
        for k in range(n_out):
            f = frames[int(k * fps / args.fps) % len(frames)]
            tiles = []
            for i, (r, c) in enumerate(cells):
                t = Image.fromarray(f[r * side:(r + 1) * side, c * side:(c + 1) * side]).resize((args.tile, args.tile), Image.LANCZOS)
                if i == 0:
                    d = ImageDraw.Draw(t)
                    d.rectangle([0, args.tile - 38, 110, args.tile], fill=(40, 40, 40))
                    d.text((8, args.tile - 37), name, fill=(255, 255, 255), font=font)
                tiles.append(np.asarray(t))
            clip.append(np.concatenate(tiles, axis=1))
        rows.append(np.stack(clip))
        print(f"{name}: {len(frames)} frames at {fps} fps", flush=True)
    grid = np.concatenate(rows, axis=1)
    imageio.mimsave(f"{args.out}.mp4", list(grid), fps=args.fps, macro_block_size=2, quality=8)
    imageio.imwrite(f"{args.out}.png", grid[0][::2, ::2])
    print(f"wrote {args.out}.mp4 {grid.shape}")


if __name__ == "__main__":
    main()

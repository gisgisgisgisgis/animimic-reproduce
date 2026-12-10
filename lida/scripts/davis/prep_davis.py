"""Turn a DAVIS 2017 sequence into a white-background square clip with exact masks, like prep_real_camel.py.

The animal is cut out with DAVIS's own annotation (object id 1), composited on white, and cropped with one fixed
square around the union of its boxes over the chosen frames (padded with white where the square leaves the image).

  python scripts/davis/prep_davis.py --davis /path/to/DAVIS --name bear --seq data/davis_bear
Writes <seq>/input_video.mp4, <seq>/rgba/%05d.png, <seq>/frame0.png, <seq>/frame0_mask.png, <seq>/davis_crop.json.
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--davis", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--num_frames", type=int, default=32)
    ap.add_argument("--margin", type=float, default=1.25, help="square side / longest side of the union box")
    ap.add_argument("--obj", type=int, default=1)
    args = ap.parse_args()

    root = Path(args.davis)
    jpgs = sorted((root / "JPEGImages/480p" / args.name).glob("*.jpg"))
    pick = list(range(args.start, len(jpgs), args.stride))[: args.num_frames]
    rgbs, masks = [], []
    for i in pick:
        rgbs.append(np.asarray(Image.open(jpgs[i]).convert("RGB")))
        ann = np.asarray(Image.open(root / "Annotations/480p" / args.name / f"{i:05d}.png"))
        masks.append(ann == args.obj)
    ys, xs = np.nonzero(np.any(np.stack(masks), 0))
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(round(max(x1 - x0, y1 - y0) * args.margin / 2)) * 2  # even, for the h264 encoder
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    left, top = cx - side // 2, cy - side // 2

    seq = Path(args.seq)
    (seq / "rgba").mkdir(parents=True, exist_ok=True)
    frames = []
    for k, (rgb, m) in enumerate(zip(rgbs, masks)):
        rgba = np.dstack([rgb, (m * 255).astype(np.uint8)])
        canvas = Image.new("RGBA", (side, side), (255, 255, 255, 0))
        canvas.paste(Image.fromarray(rgba, "RGBA"), (-left, -top))
        canvas.save(seq / "rgba" / f"{k:05d}.png")
        white = Image.new("RGBA", canvas.size, (255, 255, 255, 255))
        white.alpha_composite(canvas)
        frames.append(np.asarray(white.convert("RGB")))
        if k == 0:
            imageio.imwrite(seq / "frame0.png", frames[0])
            imageio.imwrite(seq / "frame0_mask.png", ((np.asarray(canvas)[..., 3] > 127) * 255).astype(np.uint8))
    imageio.mimsave(seq / "input_video.mp4", frames, fps=24 / args.stride, quality=10, macro_block_size=1)
    json.dump({"name": args.name, "davis_frames": pick, "crop_left": int(left), "crop_top": int(top), "side": side,
               "fps": 24 / args.stride}, open(seq / "davis_crop.json", "w"), indent=1)
    print(f"{args.name}: {len(frames)} frames (DAVIS {pick[0]}..{pick[-1]} step {args.stride}), crop {side}px -> {seq}")


if __name__ == "__main__":
    main()

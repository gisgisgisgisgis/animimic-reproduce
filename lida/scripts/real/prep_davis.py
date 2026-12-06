"""Turn a DAVIS 2017 clip (JPEG frames + per-object masks) into a sequence like the ActionMesh camel: the animal on a
white background, RGBA frames whose alpha is DAVIS's own mask, and frame 0 with its mask for the image-to-3D step.

DAVIS cameras follow the animal (pan, sometimes zoom). Stage 1 fits a root motion per frame, which takes up the pan
as long as the animal stays in the picture; frames where the mask touches the image border are reported, because a
cut-off silhouette pulls the fit inward.
1. Frames: --start, --step, --num (frame k of the sequence is DAVIS frame start + k * step).
2. Object: --obj keeps these label ids (default: every non-zero label).
3. Crop: one square for the whole clip around the union of the chosen frames' masks, --margin of its side on each
   side, padded with white where it leaves the image, resized to --size.

  .venv/bin/python scripts/real/prep_davis.py --davis data/davis2017_raw/DAVIS --clip bear --seq data/davis_bear \
      --start 0 --step 3 --num 24
Writes <seq>/rgba/%05d.png, <seq>/masks_full/%05d.png, <seq>/input_video.mp4, <seq>/frame0.png,
<seq>/frame0_mask.png, <seq>/frame0_rgba.png and <seq>/davis_source.json.
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--davis", required=True, help="folder holding JPEGImages/ and Annotations/")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--num", type=int, default=24)
    ap.add_argument("--obj", type=int, nargs="*", default=None)
    ap.add_argument("--margin", type=float, default=0.08)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--fps", type=float, default=8.0, help="only the mp4's nominal rate")
    args = ap.parse_args()
    root = Path(args.davis)
    jpgs = sorted((root / "JPEGImages" / "480p" / args.clip).glob("*.jpg"))
    anns = sorted((root / "Annotations" / "480p" / args.clip).glob("*.png"))
    assert len(jpgs) == len(anns) > 0, (len(jpgs), len(anns))
    idx = [args.start + k * args.step for k in range(args.num)]
    assert idx[-1] < len(jpgs), f"{args.clip} has {len(jpgs)} frames, asked up to {idx[-1]}"

    rgbs, masks, edge = [], [], []
    for i in idx:
        rgb = np.asarray(Image.open(jpgs[i]).convert("RGB"))
        lab = np.asarray(Image.open(anns[i]))  # palette image: 0 background, 1..N objects
        m = np.isin(lab, args.obj) if args.obj else (lab > 0) & (lab < 255)
        rgbs.append(rgb)
        masks.append(m)
        border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
        edge.append(int(border.sum()))
    H, W = masks[0].shape
    ys, xs = np.nonzero(np.any(masks, axis=0))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = max(y1 - y0, x1 - x0)
    side = int(round(side * (1 + 2 * args.margin)))
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    top, left = int(round(cy - side / 2)), int(round(cx - side / 2))

    seq = Path(args.seq)
    (seq / "rgba").mkdir(parents=True, exist_ok=True)
    (seq / "masks_full").mkdir(exist_ok=True)
    frames = []
    for k, (rgb, m) in enumerate(zip(rgbs, masks)):
        canvas = np.zeros((side, side, 4), np.uint8)
        canvas[..., :3] = 255
        sy0, sx0 = max(top, 0), max(left, 0)
        sy1, sx1 = min(top + side, H), min(left + side, W)
        canvas[sy0 - top:sy1 - top, sx0 - left:sx1 - left, :3] = rgb[sy0:sy1, sx0:sx1]
        canvas[sy0 - top:sy1 - top, sx0 - left:sx1 - left, 3] = m[sy0:sy1, sx0:sx1] * 255
        im = Image.fromarray(canvas, "RGBA").resize((args.size, args.size), Image.LANCZOS)
        a = (np.asarray(im)[..., 3] > 127)
        rgba = np.asarray(im).copy()
        rgba[..., 3] = a * 255
        Image.fromarray(rgba, "RGBA").save(seq / "rgba" / f"{k:05d}.png")
        Image.fromarray((a * 255).astype(np.uint8)).save(seq / "masks_full" / f"{k:05d}.png")
        white = np.where(a[..., None], rgba[..., :3], 255).astype(np.uint8)
        frames.append(white)
        if k == 0:
            imageio.imwrite(seq / "frame0.png", white)
            imageio.imwrite(seq / "frame0_mask.png", (a * 255).astype(np.uint8))
            Image.fromarray(rgba, "RGBA").save(seq / "frame0_rgba.png")
    imageio.mimsave(seq / "input_video.mp4", frames, fps=args.fps, quality=10, macro_block_size=1)
    info = {"clip": args.clip, "davis_frames": idx, "obj": args.obj, "crop_top_left_side": [top, left, side],
            "image_hw": [H, W], "size": args.size, "border_pixels": edge}
    json.dump(info, open(seq / "davis_source.json", "w"), indent=1)
    cut = [k for k, e in enumerate(edge) if e > 0]
    print(f"{args.clip}: {len(frames)} frames (DAVIS {idx[0]}..{idx[-1]} step {args.step}), crop {side}px at "
          f"({top},{left}) -> {args.size}; mask touches the image border in frames {cut if cut else 'none'}")


if __name__ == "__main__":
    main()

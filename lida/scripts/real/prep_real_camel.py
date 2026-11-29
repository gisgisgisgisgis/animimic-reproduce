"""Turn ActionMesh's davis_camel example (16 RGBA frames, background already removed) into a white-background
video like the paper's project-page clips, plus exact masks from the alpha channel.

The camel touches the left and right image borders, so each 512 frame is pasted onto a larger white canvas
(pad px per side) to keep the whole body inside the camera.

  python scripts/real/prep_real_camel.py --src data/real_camel/source --seq data/real_camel --pad 64
Writes <seq>/input_video.mp4 (white bg), <seq>/rgba/%05d.png (padded RGBA), <seq>/frame0.png, <seq>/frame0_mask.png.
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--pad", type=int, default=64)
    ap.add_argument("--fps", type=float, default=8.0, help="only the mp4's nominal rate")
    args = ap.parse_args()
    seq = Path(args.seq)
    (seq / "rgba").mkdir(parents=True, exist_ok=True)
    frames = []
    for i, p in enumerate(sorted(Path(args.src).glob("*.png"))):
        im = Image.open(p).convert("RGBA")
        W = im.width + 2 * args.pad
        canvas = Image.new("RGBA", (W, W), (255, 255, 255, 0))
        canvas.paste(im, (args.pad, args.pad))
        canvas.save(seq / "rgba" / f"{i:05d}.png")
        white = Image.new("RGBA", canvas.size, (255, 255, 255, 255))
        white.alpha_composite(canvas)
        rgb = np.asarray(white.convert("RGB"))
        frames.append(rgb)
        if i == 0:
            imageio.imwrite(seq / "frame0.png", rgb)
            imageio.imwrite(seq / "frame0_mask.png", ((np.asarray(canvas)[..., 3] > 127) * 255).astype(np.uint8))
    imageio.mimsave(seq / "input_video.mp4", frames, fps=args.fps, quality=10, macro_block_size=1)
    print(f"{len(frames)} frames, {frames[0].shape[1]}x{frames[0].shape[0]} -> {seq}")


if __name__ == "__main__":
    main()

"""ActionMesh (given our rest mesh) vs ours on the real camel, same mesh, texture and cameras.

Stacks two compare_with_paper.py videos (panels: video | paper | result | +90 deg | -45 deg): top row ActionMesh,
bottom row ours, each as video | result | +90 | -45, with labels.

  python tests/real_camel_am_vs_ours.py --am outputs/real_camel/compare_am.mp4 \
      --ours outputs/real_camel/compare_ours_arap.mp4 --out outputs/real_camel/am_vs_ours

Any two such videos work; --top_name / --top_short / --bottom_name / --bottom_short set the row labels.
"""
import argparse

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--am", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=360)
    ap.add_argument("--top_name", default="ActionMesh", help="label of the top row's result panel")
    ap.add_argument("--top_short", default="ActionMesh", help="prefix of the top row's +90 / -45 labels")
    ap.add_argument("--bottom_name", default="我們（Stage 1+ARAP）")
    ap.add_argument("--bottom_short", default="我們")
    args = ap.parse_args()
    try:
        font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 24)
    except OSError:
        font = ImageFont.load_default()
    am = list(imageio.get_reader(args.am).iter_data())
    ours = list(imageio.get_reader(args.ours).iter_data())
    w = am[0].shape[1] // 5

    def row(f, names):
        out = []
        for k, n in zip((0, 2, 3, 4), names):
            im = Image.fromarray(f[:, k * w:(k + 1) * w]).resize((args.size, args.size), Image.LANCZOS)
            ImageDraw.Draw(im).text((10, 8), n, fill=(200, 0, 0), font=font)
            out.append(np.asarray(im))
        return np.concatenate(out, 1)

    top = ["輸入影片", args.top_name, f"{args.top_short} +90°", f"{args.top_short} −45°"]
    bottom = ["輸入影片", args.bottom_name, f"{args.bottom_short} +90°", f"{args.bottom_short} −45°"]
    frames = [np.concatenate([row(a, top), row(o, bottom)], 0) for a, o in zip(am, ours)]
    imageio.mimsave(f"{args.out}.mp4", frames, fps=6, macro_block_size=2, quality=9)
    n = len(frames) // 2  # the source videos loop the sequence twice
    imageio.imwrite(f"{args.out}.png", np.concatenate([frames[i] for i in (0, n // 2, n - 1)], 0))
    print(f"wrote {args.out}.mp4/.png ({len(frames)} frames)")


if __name__ == "__main__":
    main()

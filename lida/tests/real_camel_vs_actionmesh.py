"""Side by side: ActionMesh's own camel result (README GIF: input | three normal-shaded views) above ours
(compare_with_paper.py video: video | ours at the input camera | +90 deg | -45 deg), time-aligned by index.

  python tests/real_camel_vs_actionmesh.py --gif data/real_camel/actionmesh/camel_renders.gif \
      --ours outputs/real_camel/compare_real_512.mp4 --out outputs/real_camel/vs_actionmesh
"""
import argparse

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence


def label(img, text, font):
    im = Image.fromarray(img)
    ImageDraw.Draw(im).text((8, 6), text, fill=(200, 0, 0), font=font)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--frames", type=int, default=16, help="frames in our sequence (the mp4 loops it twice)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=320)
    args = ap.parse_args()
    S = args.size
    try:
        font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 22)
    except OSError:
        font = ImageFont.load_default()

    gif = [np.asarray(f.convert("RGB")) for f in ImageSequence.Iterator(Image.open(args.gif))]
    gw = gif[0].shape[1] // 4
    ours = [f for f in imageio.get_reader(args.ours).iter_data()][: args.frames]
    ow = ours[0].shape[1] // 5
    am_names = ["輸入（ActionMesh 的）", "ActionMesh 法線 1", "ActionMesh 法線 2", "ActionMesh 法線 3"]
    our_names = ["輸入影片", "我們（輸入視角）", "我們 +90°", "我們 −45°"]
    rows = []
    for t in range(args.frames):
        g = gif[round(t * (len(gif) - 1) / (args.frames - 1))]
        top = [label(np.asarray(Image.fromarray(g[:, k * gw:(k + 1) * gw]).resize((S, S), Image.LANCZOS)), n, font)
               for k, n in enumerate(am_names)]
        o = ours[t]
        bot = [label(np.asarray(Image.fromarray(o[:, k * ow:(k + 1) * ow]).resize((S, S), Image.LANCZOS)), n, font)
               for k, n in zip((0, 2, 3, 4), our_names)]
        rows.append(np.concatenate([np.concatenate(top, 1), np.concatenate(bot, 1)], 0))
    imageio.mimsave(f"{args.out}.mp4", rows * 2, fps=6, macro_block_size=2, quality=9)
    imageio.imwrite(f"{args.out}.png", np.concatenate([rows[i] for i in (0, args.frames // 2, args.frames - 1)], 0))
    print(f"wrote {args.out}.mp4/.png")


if __name__ == "__main__":
    main()

"""Put several compare_with_paper.py videos of the same sequence side by side, one column per result.

Each input video has five panels (video | paper | result | +90 deg | -45 deg). The output grid has one column per
result and one row per view (input view, +90, -45), plus the input video at the top left, so the same view of
every result sits on one row. Writes <out>.mp4 and <out>.png (the middle frame).

  python tests/stack_compare_rows.py --out outputs/real_camel_rigs \
      --videos outputs/real_camel/compare_stage1.mp4 outputs/real_camel_dense/compare.mp4 \
               outputs/real_camel_uniform/compare.mp4 \
      --names "UniRig 原本 43 關節" "切兩段 86 關節" "均勻密度 109 關節"
"""
import argparse

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--frames", type=int, default=16, help="frames in the sequence (the videos loop it twice)")
    args = ap.parse_args()
    assert len(args.videos) == len(args.names)
    S = args.size
    try:
        font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 21)
        big = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 30)
    except OSError:
        font = big = ImageFont.load_default()

    vids = [list(imageio.get_reader(v).iter_data())[: args.frames] for v in args.videos]
    w = vids[0][0].shape[1] // 5

    def panel(frame, k, text):
        im = Image.fromarray(frame[:, k * w:(k + 1) * w]).resize((S, S), Image.LANCZOS)
        ImageDraw.Draw(im).text((10, 8), text, fill=(200, 0, 0), font=font)
        return np.asarray(im)

    def blank(text):
        im = Image.new("RGB", (S, S), "white")
        ImageDraw.Draw(im).text((S // 2, S // 2), text, fill=(60, 60, 60), font=big, anchor="mm")
        return np.asarray(im)

    views = [(2, "輸入視角"), (3, "+90°"), (4, "−45°")]
    out = []
    for t in range(args.frames):
        rows = []
        for r, (k, view) in enumerate(views):
            first = panel(vids[0][t], 0, "輸入影片") if r == 0 else blank(view)
            cells = [first] + [panel(v[t], k, f"{n}　{view}" if r == 0 else n) for v, n in zip(vids, args.names)]
            rows.append(np.concatenate(cells, 1))
        out.append(np.concatenate(rows, 0))
    imageio.mimsave(f"{args.out}.mp4", out * 2, fps=6, macro_block_size=2, quality=9)
    imageio.imwrite(f"{args.out}.png", out[args.frames // 2])
    print(f"wrote {args.out}.mp4/.png ({len(out) * 2} frames, {out[0].shape[1]}x{out[0].shape[0]})")


if __name__ == "__main__":
    main()

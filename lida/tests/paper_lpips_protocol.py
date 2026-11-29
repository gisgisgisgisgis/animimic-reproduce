"""Which LPIPS did the paper use? Table 1 reports SSIM 0.9318 and LPIPS 0.0849 for AnimaMimic (20 sequences,
input view vs the reference video), but the paper names no backbone, library, resolution or masking.

This scores the paper's own result videos from the project page (data/paper_refs/ours_k.mp4) against the matching
reference videos (ref_k.mp4), full frames, frames matched by even spacing as in compare_with_paper.py, at several
resolutions and with each LPIPS backbone given, and prints the means to set beside Table 1. Only 8 of the paper's
20 sequences are on the project page, and the page videos are re-encoded, so expect closeness, not equality.

  python tests/paper_lpips_protocol.py --nets alex vgg --sizes 0 512 256 --out outputs/paper_lpips_protocol.json
(--sizes 0 = the video's own resolution)
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
TABLE1 = {"ssim": 0.9318, "lpips": 0.0849}


def frames(path):
    return [f[..., :3] for f in imageio.get_reader(path).iter_data()]


def resize(f, s):
    return f if s == 0 else np.asarray(Image.fromarray(f).resize((s, s), Image.LANCZOS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default=str(ROOT / "data/paper_refs"))
    ap.add_argument("--nets", nargs="+", default=["alex"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[0, 512, 256])
    ap.add_argument("--also_01", action="store_true",
                    help="also score images fed in [0, 1] instead of [-1, 1] (a common mistake: lpips expects [-1, 1] "
                         "unless normalize=True, and torchmetrics' LPIPS defaults to normalize=False)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    nets = {n: lpips.LPIPS(net=n, verbose=False).eval() for n in args.nets}
    rows = []
    for k in range(1, 9):
        ref, res = frames(Path(args.refs) / f"ref_{k}.mp4"), frames(Path(args.refs) / f"ours_{k}.mp4")
        n = min(len(ref), len(res))
        ri = np.linspace(0, len(ref) - 1, n).round().astype(int)
        pi = np.linspace(0, len(res) - 1, n).round().astype(int)
        for s in args.sizes:
            a = np.stack([resize(res[i], s) for i in pi]).astype(np.float32) / 255.0
            b = np.stack([resize(ref[i], s) for i in ri]).astype(np.float32) / 255.0
            row = {"seq": k, "size": s or f"native {a.shape[2]}x{a.shape[1]}", "frames": n,
                   "ssim": float(np.mean([structural_similarity(x, y, channel_axis=2, data_range=1.0)
                                          for x, y in zip(a, b)]))}
            ta = torch.from_numpy(a).permute(0, 3, 1, 2) * 2 - 1
            tb = torch.from_numpy(b).permute(0, 3, 1, 2) * 2 - 1
            with torch.no_grad():
                for name, net in nets.items():
                    row[f"lpips_{name}"] = float(torch.cat([net(ta[i:i + 8], tb[i:i + 8]).flatten()
                                                            for i in range(0, n, 8)]).mean())
                    if args.also_01:
                        row[f"lpips_{name}_01"] = float(torch.cat([net((ta[i:i + 8] + 1) / 2, (tb[i:i + 8] + 1) / 2)
                                                                   .flatten() for i in range(0, n, 8)]).mean())
            rows.append(row)
            print({k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in row.items()}, flush=True)
    summary = {}
    for s in args.sizes:
        sel = [r for r in rows if (r["size"] == s) or (s == 0 and str(r["size"]).startswith("native"))]
        summary[str(s or "native")] = {m: round(float(np.mean([r[m] for r in sel])), 4)
                                       for m in ["ssim"] + [f"lpips_{n}{x}" for n in args.nets
                                                            for x in (["", "_01"] if args.also_01 else [""])]}
    print("Table 1 (AnimaMimic, 20 sequences):", TABLE1)
    for s, v in summary.items():
        print(f"mean over 8 page videos at {s}: {v}")
    json.dump({"table1": TABLE1, "summary": summary, "rows": rows}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

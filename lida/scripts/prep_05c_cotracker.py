"""Track foreground pixels from frame 0 with CoTracker3 (offline model), as a drop-in alternative to prep_05_alltracker.py.

The query pixels are picked exactly as in prep_05 (same seed, same mask), so both trackers follow the same points.
Writes xy (T, N, 2) and visible (T, N) in the same pixel convention as tracks.npz. The default output is
tracks_cotracker.npz: tracks.npz is never touched unless --out says so.

Weights: facebook/cotracker3 scaled_offline.pth (CC BY-NC 4.0, non-commercial use only).

  third_party/venvs/prep/bin/python scripts/prep_05c_cotracker.py --seq data/dog_mouth
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from animamimic.device import pick_device  # noqa: E402


def query_pixels(seq, num_points, seed, queries_from=""):
    """(xs, ys) integer pixels on frame 0: prep_05's random mask pixels, or the frame-0 points of another track file."""
    if queries_from:
        p = np.rint(np.load(seq / queries_from)["xy"][0] - 0.5).astype(int)
        return p[:, 0], p[:, 1]
    first = np.asarray(Image.open(seq / "masks" / "00000.png").convert("L")) > 127
    ys, xs = np.where(first)
    pick = np.random.default_rng(seed).choice(len(xs), min(num_points, len(xs)), replace=False)
    return xs[pick], ys[pick]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--repo", default=str(ROOT / "third_party/co-tracker"))
    ap.add_argument("--ckpt", default=str(ROOT / "third_party/models/cotracker3/scaled_offline.pth"))
    ap.add_argument("--num_points", type=int, default=4000)
    ap.add_argument("--queries_from", default="", help="track file in the sequence folder whose frame-0 points to follow")
    ap.add_argument("--out", default="tracks_cotracker.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    sys.path.insert(0, str(Path(args.repo).resolve()))
    from cotracker.predictor import CoTrackerPredictor

    model = CoTrackerPredictor(checkpoint=args.ckpt, offline=True, window_len=60).to(device).eval()
    print(f"device={device}")
    for s in args.seq:
        seq, t0 = Path(s), time.time()
        frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in sorted((seq / "frames").glob("*.png"))])
        xs, ys = query_pixels(seq, args.num_points, args.seed, args.queries_from)
        q = torch.from_numpy(np.stack([np.zeros(len(xs)), xs, ys], -1)).float()[None].to(device)
        video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().to(device)
        with torch.no_grad():
            xy, visible = model(video, queries=q)
        # The tracker indexes pixel centers from 0. PyTorch3D screen space puts them at +0.5.
        xy = (xy[0] + 0.5).cpu().numpy().astype(np.float32)
        visible = visible[0].cpu().numpy().astype(bool)
        visible[0] = True
        np.savez(seq / args.out, xy=xy, visible=visible)
        print(f"{seq}/{args.out}: {xy.shape[1]} tracks over {xy.shape[0]} frames; visible fraction "
              f"{visible.mean():.2f}; {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()

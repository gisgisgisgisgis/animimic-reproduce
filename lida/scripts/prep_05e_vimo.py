"""Track foreground pixels from frame 0 with VimoTracker (arXiv 2612.13468), as a drop-in alternative to
prep_05_alltracker.py. Follows the frame-0 points of an existing track file, so trackers can be compared point by point.
Writes xy (T, N, 2) and visible (T, N) in the pixel convention of tracks.npz (pixel centres at +0.5, which is also
VimoTracker's own: it rescales positions by plain multiplication).

Code Apache-2.0, weights CC BY-NC 4.0 (non-commercial). Needs CUDA with bf16, about 13 GB. Videos shorter than its
61-frame window are padded with their last frame by the model itself.

  VIMO_WEIGHTS=<weights folder> python scripts/prep_05e_vimo.py --repo <vimo-tracker clone> --seq data/real_camel
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", default="cosmos")
    ap.add_argument("--queries_from", default="tracks.npz")
    ap.add_argument("--out", default="tracks_vimo.npz")
    ap.add_argument("--chunk", type=int, default=32, help="points per pass (the paper uses 32)")
    ap.add_argument("--no_refine", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    import vimo
    tracker = vimo.load(args.model, device="cuda", refine=not args.no_refine)
    for s in args.seq:
        seq, t0 = Path(s), time.time()
        frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in sorted((seq / "frames").glob("*.png"))])
        start = np.load(seq / args.queries_from)["xy"][0]
        # neighbouring points share a pass and attend to each other: a fixed shuffle spreads every pass over the animal
        order = np.random.default_rng(0).permutation(len(start))
        q = np.concatenate([np.zeros((len(start), 1), np.float32), start[order]], 1).astype(np.float32)
        xy, visible = tracker(torch.from_numpy(frames), torch.from_numpy(q), chunk=args.chunk)
        back = np.argsort(order)
        xy, visible = xy.float().cpu().numpy()[:, back], visible.cpu().numpy()[:, back].astype(bool)
        assert xy.shape == (len(frames), len(start), 2) and np.isfinite(xy).all()
        off = np.linalg.norm(xy[0] - start, axis=-1).max()
        visible[0] = True
        np.savez(seq / args.out, xy=xy.astype(np.float32), visible=visible)
        print(f"{seq.name}/{args.out}: {xy.shape[1]} tracks over {xy.shape[0]} frames; visible {visible.mean():.3f}; frame-0 "
              f"offset at most {off:.2f} px; {time.time() - t0:.1f} s; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
              flush=True)


if __name__ == "__main__":
    main()

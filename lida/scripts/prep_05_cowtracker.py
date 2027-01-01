"""Track foreground pixels from the reference frame (--ref, default 0) with CoWTracker, as a drop-in for
prep_05_alltracker.py. The pipeline's default tracker (configs/base.yaml).

Same query points as prep_05_alltracker.py (num_points pixels drawn with the same seed from the frame-0 mask) and the
same output, <seq>/tracks.npz with xy (T, N, 2) in pixels with centers at +0.5 and visible (T, N). The model call
follows the upper project's src/animimic/cowtracker_worker.py on the feature/cowtracker branch: frames scaled to
336 px wide and padded to a multiple of 112, dense track/vis/conf fields sampled at the query points.
CoWTracker gives a visibility probability; visible = vis > --vis_thr. The raw vis and conf are stored too.

  python scripts/prep_05_cowtracker.py --seq data/davis_t2_bear --repo /path/to/cowtracker
"""
import argparse
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CKPT_REPO, CKPT_FILE, CKPT_REV = "facebook/cowtracker", "cowtracker_model.pth", "860b85cfb3a63b91780535689c262b3e595b6082"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--repo", required=True, help="clone of facebookresearch/cowtracker")
    ap.add_argument("--num_points", type=int, default=4000)
    ap.add_argument("--vis_thr", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=336, help="tracking resolution (the upper project uses 336)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref", type=int, default=0, help="frame the queries start on (the one the rest mesh was made "
                    "from); the clip is then tracked forward from it and, time-reversed, backward from it")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo).resolve()))
    xformers = ModuleType("xformers")  # use torch attention, as the upper project's worker does
    xformers.ops = ModuleType("xformers.ops")
    sys.modules.update({"xformers": xformers, "xformers.ops": xformers.ops})
    from cowtracker import CoWTracker
    from cowtracker.layers import video_transformer
    from huggingface_hub import hf_hub_download

    video_transformer.replace_attention_with_flash3 = lambda module: module
    model = CoWTracker()
    ckpt = torch.load(hf_hub_download(CKPT_REPO, CKPT_FILE, revision=CKPT_REV), map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(model._remap_legacy_state_dict(ckpt.get("model", ckpt)), strict=True, assign=True)
    model.cuda().eval()

    seq = Path(args.seq)
    paths = sorted((seq / "frames").glob("*.png"))
    frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
    H, W = frames.shape[1:3]
    first = np.asarray(Image.open(seq / "masks" / f"{args.ref:05d}.png").convert("L")) > 127
    ys, xs = np.where(first)
    pick = np.random.default_rng(args.seed).choice(len(xs), min(args.num_points, len(xs)), replace=False)
    points = np.stack([xs[pick], ys[pick]], -1).astype(np.float32)  # pixel indices, centers at 0

    sw = min(W, args.width)
    sh = max(1, round(H * sw / W))
    scale = np.array([sw / W, sh / H], dtype=np.float32)
    rgb = F.interpolate(torch.from_numpy(frames).permute(0, 3, 1, 2).float(), (sh, sw), mode="bilinear",
                        align_corners=False, antialias=True)
    rgb = F.pad(rgb, (0, -sw % 112, 0, -sh % 112), mode="replicate").cuda()
    ph, pw = rgb.shape[-2:]
    grid = ((points + 0.5) * scale - 0.5) / np.array([pw - 1, ph - 1]) * 2 - 1
    grid = torch.as_tensor(grid, device=rgb.device, dtype=torch.float32)[None, None]

    def track(clip):  # the queries are on the clip's first frame
        with torch.inference_mode():
            out = model(clip)
            sample = lambda field: F.grid_sample(field, grid.expand(len(clip), -1, -1, -1), align_corners=True,  # noqa: E731
                                                 padding_mode="border")[:, :, 0]
            return (sample(out["track"][0].permute(0, 3, 1, 2)).transpose(1, 2).float().cpu().numpy(),
                    sample(out["vis"][0, :, None])[:, 0].float().cpu().numpy(),
                    sample(out["conf"][0, :, None])[:, 0].float().cpu().numpy())

    r = args.ref
    parts = []
    if r > 0:  # a part is at least 8 frames long: short ones are padded by repeating the last frame
        back = rgb[:r + 1].flip(0)
        back = torch.cat([back, back[-1:].expand(max(0, 8 - len(back)), -1, -1, -1)])
        parts.append([x[1:r + 1][::-1] for x in track(back)])
    fwd = rgb[r:]
    n = len(fwd)
    fwd = torch.cat([fwd, fwd[-1:].expand(max(0, 8 - n), -1, -1, -1)])
    parts.append([x[:n] for x in track(fwd)])
    xy, vis, conf = (np.concatenate(p) for p in zip(*parts))
    xy = (xy + 0.5) / scale - 0.5
    xy[r] = points
    xy = xy + 0.5  # lida's convention (prep_05_alltracker.py): pixel centers at +0.5
    if not (np.isfinite(xy).all() and np.isfinite(vis).all()):
        raise RuntimeError("CoWTracker returned nonfinite tracks")
    visible = vis > args.vis_thr
    visible[r] = True
    np.savez(seq / "tracks.npz", xy=xy.astype(np.float32), visible=visible, vis=vis.astype(np.float32),
             conf=conf.astype(np.float32), tracker="cowtracker", ref=r)
    print(f"Wrote {xy.shape[1]} CoWTracker tracks over {xy.shape[0]} frames; visible fraction {visible.mean():.2f}, "
          f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()

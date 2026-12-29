"""Track foreground pixels from the reference frame (frame 0 unless <seq>/ref_frame.json says) with AllTracker:
from frame k, one pass over frames k..T-1 and one over k..0 (AllTracker tracks from the first frame it is given). Run in the AllTracker repo's env.

Follows the repo's demo.py: forward_sliding returns flow (B, T, 2, H, W) and
visconf (B, T, 2, H, W), and the demo thresholds channel 1 of visconf.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from animamimic.device import pick_device  # noqa: E402
from animamimic.refframe import ref_frame  # noqa: E402

WEIGHTS = "https://huggingface.co/aharley/alltracker/resolve/main/alltracker.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--repo", required=True, help="path to a clone of aharley/alltracker")
    ap.add_argument("--num_points", type=int, default=4000)
    ap.add_argument("--conf_thr", type=float, default=0.1)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--window_len", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"device={device}")
    if device.type != "cuda":
        # forward_sliding calls .cuda() directly on its image chunks.
        torch.Tensor.cuda = lambda self, *a, **k: self.to(device)

    sys.path.insert(0, str(Path(args.repo).resolve()))
    from nets.alltracker import Net

    seq = Path(args.seq)
    paths = sorted((seq / "frames").glob("*.png"))
    frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
    H, W = frames.shape[1:3]
    if H % 8 or W % 8:
        raise ValueError(f"AllTracker needs sides divisible by 8, got {W}x{H}.")
    ref = ref_frame(seq)
    first = np.asarray(Image.open(seq / "masks" / f"{ref:05d}.png").convert("L")) > 127

    model = Net(args.window_len)
    state = torch.hub.load_state_dict_from_url(WEIGHTS, map_location="cpu")
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    torch.set_grad_enabled(False)

    ys, xs = np.where(first)
    pick = np.random.default_rng(args.seed).choice(len(xs), min(args.num_points, len(xs)), replace=False)

    def track(order):
        """Tracks of the picked pixels of frames[order[0]] over frames[order]: xy (t, N, 2), conf (t, 2, N)."""
        rgbs = torch.from_numpy(frames[order]).permute(0, 3, 1, 2)[None].float().to(device)
        flows, visconf, _, _ = model.forward_sliding(rgbs, iters=args.iters, sw=None, is_training=False)
        xq, yq = torch.from_numpy(xs[pick]).to(flows.device), torch.from_numpy(ys[pick]).to(flows.device)
        flow_at = flows[0, :, :, yq, xq].permute(0, 2, 1)  # (t, N, 2)
        query = torch.stack((xq, yq), -1).float()[None]
        # The tracker indexes pixel centers from 0. PyTorch3D screen space puts them at +0.5.
        return (flow_at + query + 0.5).cpu(), visconf[0, :, :, yq, xq].cpu()

    T = len(frames)
    xy, conf = track(np.arange(ref, T))
    if ref > 0:  # frames ref, ref-1, ..., 0; drop the repeated reference frame and put them in time order
        xb, cb = track(np.arange(ref, -1, -1))
        xy, conf = torch.cat([xb[1:].flip(0), xy]), torch.cat([cb[1:].flip(0), conf])
    visible = conf[:, 1] > args.conf_thr
    visible[ref] = True

    np.savez(
        seq / "tracks.npz", xy=xy.numpy().astype(np.float32), visible=visible.numpy(), ref=ref,
        channel0=conf[:, 0].numpy().astype(np.float32), channel1=conf[:, 1].numpy().astype(np.float32),
    )
    print(f"Wrote {xy.shape[1]} tracks over {xy.shape[0]} frames; visible fraction {float(visible.float().mean()):.2f}")


if __name__ == "__main__":
    main()

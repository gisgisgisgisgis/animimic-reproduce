"""Extra AllTracker tracks that start on later frames, where the frame-0 tracks leave part of the animal uncovered.

prep_05_alltracker.py puts every query on frame 0's mask, so surface that is hidden at frame 0 (a far leg behind the
near one, the far side of a turning head) never gets a track, however well AllTracker could follow it. This script
walks the frames in order. At frame k it marks mask pixels farther than r from every visible track (frame-0 tracks
and the ones added so far; r = 3x the frame-0 query spacing). If those holes cover more than --hole_thr of the mask,
it puts queries on them at the frame-0 density and tracks them forward from k with AllTracker on frames k..T-1.
Frames before k are marked not visible: the point was hidden there, which is why it had no track.

Writes <seq>/tracks_anchor.npz: xy (T, M, 2) in the same pixel convention as tracks.npz, visible (T, M),
channel1 (T, M), query_frame (M,). tracks.npz is left as it is. Stage 1 lifts these onto the mesh at their query
frame using an earlier Stage 1 result (run_animamimic.py --extra_tracks ... --extra_from .../stage1.npz).
Run in the AllTracker env, like prep_05:

  third_party/venvs/prep/bin/python scripts/prep_05b_alltracker_anchors.py --seq data/hf_moose --repo third_party/alltracker
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from animamimic.device import pick_device  # noqa: E402

WEIGHTS = "https://huggingface.co/aharley/alltracker/resolve/main/alltracker.pth"


def holes_at(mask, xy, visible, r):
    """Mask pixels farther than r from every visible track. xy uses the tracker's pixel-centre-at-0 convention."""
    H, W = mask.shape
    p = np.rint(xy[visible]).astype(int)
    p = p[(p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)]
    occ = np.zeros((H, W), bool)
    occ[p[:, 1], p[:, 0]] = True
    return mask & (distance_transform_edt(~occ) > r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--repo", required=True, help="path to a clone of aharley/alltracker")
    ap.add_argument("--hole_thr", type=float, default=0.005, help="start new tracks when holes exceed this share of the mask")
    ap.add_argument("--min_pixels", type=int, default=40, help="and cover at least this many pixels")
    ap.add_argument("--min_queries", type=int, default=60)
    ap.add_argument("--max_anchors", type=int, default=8)
    ap.add_argument("--conf_thr", type=float, default=0.1)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--window_len", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"device={device}")
    if device.type != "cuda":
        torch.Tensor.cuda = lambda self, *a, **k: self.to(device)  # forward_sliding calls .cuda() on its chunks
    sys.path.insert(0, str(Path(args.repo).resolve()))
    from nets.alltracker import Net

    seq = Path(args.seq)
    frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in sorted((seq / "frames").glob("*.png"))])
    masks = np.stack([np.asarray(Image.open(p).convert("L")) > 127 for p in sorted((seq / "masks").glob("*.png"))])
    T = len(frames)
    base = np.load(seq / "tracks.npz")
    xy_all = [base["xy"] - 0.5]                                   # back to the tracker's convention while we work
    vis_all = [base["visible"]]
    spacing = np.sqrt(masks[0].sum() / base["xy"].shape[1])
    r = 3.0 * spacing

    model = Net(args.window_len)
    state = torch.hub.load_state_dict_from_url(WEIGHTS, map_location="cpu")
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    torch.set_grad_enabled(False)
    rng = np.random.default_rng(args.seed)

    new_xy, new_vis, new_c1, new_q = [], [], [], []
    for k in range(1, T - 1):
        if len(new_q) >= args.max_anchors:
            break
        holes = holes_at(masks[k], np.concatenate([x[k] for x in xy_all]), np.concatenate([v[k] for v in vis_all]), r)
        share = holes.sum() / masks[k].sum()
        if share <= args.hole_thr or holes.sum() < args.min_pixels:
            continue
        ys, xs = np.where(holes)
        n = int(min(len(xs), max(args.min_queries, round(len(xs) / spacing ** 2))))
        pick = rng.choice(len(xs), n, replace=False)
        clip = frames[k:]
        if len(clip) < 8:  # forward_sliding returns other shapes for very short clips; repeat the last frame, drop it after
            clip = np.concatenate([clip, np.repeat(clip[-1:], 8 - len(clip), 0)])
        rgbs = torch.from_numpy(clip).permute(0, 3, 1, 2)[None].float().to(device)
        flows, visconf, _, _ = model.forward_sliding(rgbs, iters=args.iters, sw=None, is_training=False)
        flows, visconf = flows[:, :T - k], visconf[:, :T - k]
        xq = torch.from_numpy(xs[pick]).to(flows.device)
        yq = torch.from_numpy(ys[pick]).to(flows.device)
        fwd = (flows[0, :, :, yq, xq].permute(0, 2, 1) + torch.stack((xq, yq), -1).float()[None]).cpu().numpy()
        c1 = visconf[0, :, 1, yq, xq].cpu().numpy()
        xy = np.zeros((T, n, 2), np.float32)
        xy[:k] = fwd[0]                                          # placeholder positions; these frames are not visible
        xy[k:] = fwd
        vis = np.zeros((T, n), bool)
        vis[k:] = c1 > args.conf_thr
        vis[k] = True
        ch1 = np.zeros((T, n), np.float32)
        ch1[k:] = c1
        xy_all.append(xy)
        vis_all.append(vis)
        new_xy.append(xy), new_vis.append(vis), new_c1.append(ch1), new_q.append(np.full(n, k))
        after = holes_at(masks[k], np.concatenate([x[k] for x in xy_all]), np.concatenate([v[k] for v in vis_all]), r)
        print(f"frame {k}: holes {share * 100:.1f}% of the mask -> {n} new tracks, holes now "
              f"{after.sum() / masks[k].sum() * 100:.1f}%; visible after k {vis[k:].mean():.2f}", flush=True)

    if not new_q:
        print("No frame has holes above the threshold; nothing written.")
        return
    np.savez(seq / "tracks_anchor.npz", xy=(np.concatenate(new_xy, 1) + 0.5).astype(np.float32),  # +0.5 like tracks.npz
             visible=np.concatenate(new_vis, 1), channel1=np.concatenate(new_c1, 1),
             query_frame=np.concatenate(new_q).astype(np.int32))
    print(f"Wrote {sum(len(q) for q in new_q)} tracks from {len(new_q)} start frames "
          f"{[int(q[0]) for q in new_q]} to {seq / 'tracks_anchor.npz'}")


if __name__ == "__main__":
    main()

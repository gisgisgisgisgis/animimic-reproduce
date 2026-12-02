"""Run CoWTracker in a separate process to isolate its bundled VGGT."""
import argparse
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import torch.nn.functional as F


def track(frames, points, repo, checkpoint):
    sys.path.insert(0, str(repo))
    # Use Torch attention with the pipeline's pinned PyTorch build.
    xformers = ModuleType("xformers")
    xformers.ops = ModuleType("xformers.ops")
    sys.modules.update({"xformers": xformers, "xformers.ops": xformers.ops})
    from cowtracker import CoWTracker
    from cowtracker.layers import video_transformer

    video_transformer.replace_attention_with_flash3 = lambda module: module
    if checkpoint is None:
        from huggingface_hub import hf_hub_download
        checkpoint = hf_hub_download("facebook/cowtracker", "cowtracker_model.pth",
                                     revision="860b85cfb3a63b91780535689c262b3e595b6082")
    model = CoWTracker()
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = model._remap_legacy_state_dict(checkpoint_data.get("model", checkpoint_data))
    model.load_state_dict(state, strict=True, assign=True)
    model.cuda().eval()
    del state, checkpoint_data

    height, width = frames.shape[1:3]
    scaled_width = min(width, 336)
    scaled_height = max(1, round(height * scaled_width / width))
    scale = np.array([scaled_width / width, scaled_height / height], dtype=np.float32)
    rgb = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    rgb = F.interpolate(rgb, (scaled_height, scaled_width), mode="bilinear",
                        align_corners=False, antialias=True)
    # The backbone and feature pyramid require both dimensions to be divisible by 112.
    rgb = F.pad(rgb, (0, -scaled_width % 112, 0, -scaled_height % 112), mode="replicate").cuda()
    padded_height, padded_width = rgb.shape[-2:]
    grid = ((points + .5) * scale - .5) / np.array([padded_width - 1, padded_height - 1]) * 2 - 1
    grid = torch.as_tensor(grid, device=rgb.device, dtype=torch.float32)[None, None]
    grid = grid.expand(len(rgb), -1, -1, -1)
    with torch.inference_mode():
        result = model(rgb)

        def sample(field):
            return F.grid_sample(field, grid, align_corners=True, padding_mode="border")[:, :, 0]

        xy = sample(result["track"][0].permute(0, 3, 1, 2)).transpose(1, 2).cpu().numpy()
        visibility = sample(result["vis"][0, :, None])[:, 0].cpu().numpy()
        confidence = sample(result["conf"][0, :, None])[:, 0].cpu().numpy()

    tracks = (xy + .5) / scale - .5
    tracks[0] = points
    if not all(np.isfinite(array).all() for array in (tracks, visibility, confidence)):
        raise RuntimeError("CoWTracker returned nonfinite tracking data")
    return tracks, visibility, confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    with np.load(args.input) as data:
        results = track(data["frames"], data["points"], args.repo, args.checkpoint)
    np.savez(args.output, tracks=results[0], visibility=results[1], confidence=results[2])

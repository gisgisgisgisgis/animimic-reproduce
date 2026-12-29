"""The reference frame: the video frame the rest mesh is made from (shape), placed in (fit) and textured from (bake),
where the tracks start (tracks) and the masks are prompted (SAM2). Frame 0 unless the shape step picked another one.

<seq>/ref_frame.json: {"frame": index in <seq>/frames, "video_frame": index in the input video, "num_frames": n}
A clip's articulations can only be closed by a rig, not opened: a mouth that is shut in the rest mesh cannot open.
So the mesh can be made from any frame; scripts that used frame 0 read ref_frame(seq) instead.
Pure json, so every environment (AllTracker, SAM2, Hunyuan) can import it.
"""
import json
from pathlib import Path

import numpy as np


def picked_frames(n_video, num_frames):
    """The video frames prep_02_import_video.py keeps (as <seq>/frames/00000.png, ...)."""
    return np.linspace(0, n_video - 1, min(num_frames, n_video)).round().astype(int)


def ref_frame(seq):
    p = Path(seq) / "ref_frame.json"
    return int(json.load(open(p))["frame"]) if p.exists() else 0


def write(seq, frame, video_frame, num_frames):
    json.dump({"frame": int(frame), "video_frame": int(video_frame), "num_frames": int(num_frames)},
              open(Path(seq) / "ref_frame.json", "w"))

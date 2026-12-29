import json

import numpy as np

from animamimic import refframe


def test_picked_frames_match_import(tmp_path):
    # prep_02_import_video.py keeps linspace(0, n-1, num_frames) rounded; the shape step must use the same frames
    assert list(refframe.picked_frames(121, 32)[:3]) == [0, 4, 8]
    assert refframe.picked_frames(121, 32)[-1] == 120
    assert len(refframe.picked_frames(10, 32)) == 10


def test_ref_frame_default_and_written(tmp_path):
    assert refframe.ref_frame(tmp_path) == 0
    refframe.write(tmp_path, 19, 74, 32)
    assert refframe.ref_frame(tmp_path) == 19
    assert json.load(open(tmp_path / "ref_frame.json"))["video_frame"] == 74


def test_backward_and_forward_tracks_join_in_time_order():
    # prep_05_alltracker.py: tracks over frames ref..T-1 and ref..0, joined without repeating ref
    T, ref = 6, 2
    fwd = np.arange(ref, T)
    bwd = np.arange(ref, -1, -1)
    joined = np.concatenate([bwd[1:][::-1], fwd])
    assert list(joined) == list(range(T))

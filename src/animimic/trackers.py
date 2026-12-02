"""Tracker configuration shared by the pipeline and dependency checker."""
import subprocess
import sys
import tempfile
from pathlib import Path


def tracker_backend(config):
    backend = config.get("tracker_backend", "alltracker").lower()
    if backend not in ("alltracker", "cowtracker"):
        raise ValueError(f"Unsupported tracker backend: {backend}")
    return backend


def tracker_repo(config):
    backend = tracker_backend(config)
    return Path(config.get(f"{backend}_repo", f"third_party/{backend}")).resolve()


def track_frames(frames, points, config):
    import numpy as np
    from .models import release, track_frames as track_alltracker

    if tracker_backend(config) == "cowtracker":
        repo = tracker_repo(config)
        if not (repo / "cowtracker" / "models" / "cowtracker.py").is_file():
            raise RuntimeError(f"Install CoWTracker at {repo} with scripts/03_install_pipeline.sh")
        command = [sys.executable, str(Path(__file__).with_name("cowtracker_worker.py"))]
        checkpoint = config.get("cowtracker_checkpoint")
        with tempfile.TemporaryDirectory(prefix="animimic-cowtracker-") as directory:
            source = Path(directory) / "input.npz"
            output = Path(directory) / "output.npz"
            np.savez(source, frames=frames, points=points.detach().cpu().numpy())
            command.extend([str(source), str(output), str(repo)])
            if checkpoint:
                command.extend(["--checkpoint", str(Path(checkpoint).resolve())])
            release()
            subprocess.run(command, check=True)
            with np.load(output) as data:
                return data["tracks"], data["visibility"], data["confidence"]
    return track_alltracker(frames, points, config)

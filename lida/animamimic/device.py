"""Device selection. CUDA is the primary target; MPS and CPU are fallbacks."""
import torch


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def physics_device(device: torch.device) -> torch.device:
    """FEM needs float64 and batched SVD, which MPS does not provide. Consumer CUDA cards (e.g. RTX 4090) run
    float64 at 1/64 of float32, so ANIMAMIMIC_PHYSICS_DEVICE=cpu moves the physics to the CPU there as well."""
    import os
    forced = os.environ.get("ANIMAMIMIC_PHYSICS_DEVICE")
    if forced:
        return torch.device(forced)
    return torch.device("cpu") if device.type == "mps" else device

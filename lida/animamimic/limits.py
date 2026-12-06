"""Range of motion per joint (not in the paper). After every optimizer step each listed joint's local rotation moves to
the nearest allowed one, the same way legs.py holds leg joints to a hinge. The limits come with the rig in a
joint_limits.json (scripts/real/blender_camel_rig_prior.py writes one):

  hinge  rotation about `axis` (rest-pose world axes, the frame of rigged.glb) kept within [lo_deg, hi_deg], plus at
         most off_deg about any other axis; the joint's translation loses its component along the axis.
  ball   at most max_deg about any axis.

Every local rotation of this rig's forward kinematics acts in the rest-pose world frame (see legs.py), so the axes need
no per-frame transform. Angles are relative to the rest pose. Joints not listed (the root) are free.
"""
import json
import math

import torch

from .rig import matrix_to_rotation_6d, rotation_6d_to_matrix


def _skew(k):
    z = torch.zeros_like(k[..., 0])
    return torch.stack((torch.stack((z, -k[..., 2], k[..., 1]), -1),
                        torch.stack((k[..., 2], z, -k[..., 0]), -1),
                        torch.stack((-k[..., 1], k[..., 0], z), -1)), -2)


def axis_angle_to_matrix(w):
    """(..., 3) rotation vectors to (..., 3, 3) matrices acting on column vectors (Rodrigues)."""
    angle = w.norm(dim=-1, keepdim=True)
    K = _skew(w / angle.clamp_min(1e-12))
    s, c = torch.sin(angle)[..., None], torch.cos(angle)[..., None]
    return torch.eye(3, dtype=w.dtype, device=w.device).expand(K.shape) + s * K + (1 - c) * (K @ K)


def matrix_to_axis_angle(R):
    """Inverse of axis_angle_to_matrix for angles below 180 degrees."""
    angle = torch.arccos(((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))
    v = torch.stack((R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]), -1)
    s = torch.sin(angle)
    scale = torch.where(s > 1e-6, angle / (2 * s).clamp_min(1e-12), 0.5 + angle ** 2 / 12)
    return v * scale[..., None]


def hinge_angle(R, n):
    """Angle of the rotation about unit axis n (per joint) closest to R, as in legs.project_to_hinge.
    R: (..., H, 3, 3), n: (H, 3). Returns (..., H)."""
    nRn = torch.einsum("hi,...hij,hj->...h", n, R, n)
    a = R.diagonal(dim1=-2, dim2=-1).sum(-1) - nRn
    b = (n[:, 0] * (R[..., 2, 1] - R[..., 1, 2]) + n[:, 1] * (R[..., 0, 2] - R[..., 2, 0])
         + n[:, 2] * (R[..., 1, 0] - R[..., 0, 1]))
    return torch.atan2(b, a)


class JointLimits:
    def __init__(self, path, joint_names, device, dtype=torch.float32):
        spec = json.load(open(path))["joints"]
        unknown = sorted(set(spec) - set(joint_names))
        if unknown:
            raise ValueError(f"{path}: joints that are not in the rig: {unknown}")
        hinge = [(joint_names.index(n), L) for n, L in spec.items() if L["type"] == "hinge"]
        ball = [(joint_names.index(n), L) for n, L in spec.items() if L["type"] == "ball"]
        f = lambda xs: torch.tensor(xs, device=device, dtype=dtype).reshape(-1)  # noqa: E731
        self.h_idx = torch.tensor([j for j, _ in hinge], device=device, dtype=torch.long)
        self.h_axis = torch.nn.functional.normalize(f([L["axis"] for _, L in hinge]).reshape(-1, 3), dim=-1)
        self.h_lo = f([math.radians(L["lo_deg"]) for _, L in hinge])
        self.h_hi = f([math.radians(L["hi_deg"]) for _, L in hinge])
        self.h_off = f([math.radians(L["off_deg"]) for _, L in hinge])
        self.b_idx = torch.tensor([j for j, _ in ball], device=device, dtype=torch.long)
        self.b_max = f([math.radians(L["max_deg"]) for _, L in ball])
        self.path, self.free = str(path), [n for n in joint_names if n not in spec]

    def __repr__(self):
        return (f"joint limits {self.path}: {len(self.h_idx)} hinges, {len(self.b_idx)} ball joints, "
                f"free: {self.free}")

    @torch.no_grad()
    def project(self, r6d, t):
        """In place. r6d: (T, K, 6), t: (T, K, 3)."""
        if len(self.h_idx):
            R = rotation_6d_to_matrix(r6d[:, self.h_idx])
            n = self.h_axis.to(R.dtype)
            theta = hinge_angle(R, n)
            off = matrix_to_axis_angle(axis_angle_to_matrix(n * theta[..., None]).transpose(-1, -2) @ R)
            off = off * (self.h_off[:, None] / off.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
            theta = torch.maximum(torch.minimum(theta, self.h_hi), self.h_lo)
            R = axis_angle_to_matrix(n * theta[..., None]) @ axis_angle_to_matrix(off)
            r6d[:, self.h_idx] = matrix_to_rotation_6d(R).to(r6d.dtype)
            th = t[:, self.h_idx]
            t[:, self.h_idx] = th - (th * n).sum(-1, keepdim=True) * n
        if len(self.b_idx):
            w = matrix_to_axis_angle(rotation_6d_to_matrix(r6d[:, self.b_idx]))
            w = w * (self.b_max[:, None] / w.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
            r6d[:, self.b_idx] = matrix_to_rotation_6d(axis_angle_to_matrix(w)).to(r6d.dtype)

    @torch.no_grad()
    def at_bound(self, r6d, tol_deg=0.5):
        """How many (frame, joint) rotations sit on a limit: hinge angle at lo/hi, off-axis or ball angle at max."""
        tol = math.radians(tol_deg)
        count = 0
        if len(self.h_idx):
            R = rotation_6d_to_matrix(r6d[:, self.h_idx])
            theta = hinge_angle(R, self.h_axis.to(R.dtype))
            off = matrix_to_axis_angle(axis_angle_to_matrix(self.h_axis * theta[..., None]).transpose(-1, -2) @ R)
            count += int(((theta < self.h_lo + tol) | (theta > self.h_hi - tol)
                          | (off.norm(dim=-1) > self.h_off - tol)).sum())
        if len(self.b_idx):
            w = matrix_to_axis_angle(rotation_6d_to_matrix(r6d[:, self.b_idx]))
            count += int((w.norm(dim=-1) > self.b_max - tol).sum())
        return count

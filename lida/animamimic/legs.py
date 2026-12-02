"""Legs of a side-on quadruped: find them on the rest mesh, find the joints that move them, and (not in the paper) hold
those joints to a hinge about the body's lateral axis, so a leg can only swing front-back.

The input view cannot see motion along the camera's depth axis, which for a side-on clip is the body's lateral axis,
so nothing in the losses stops a leg from swinging sideways; the camel's far front leg swung across the near one
(tests/leg_crossing.py). In this rig's forward kinematics every local rotation acts in the rest-pose world frame, so
a local rotation that keeps the lateral axis n fixed (R n = n) is exactly a front-back swing relative to the parent.
"""
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .rig import matrix_to_rotation_6d, rotation_6d_to_matrix


def leg_pieces(verts, faces, leg, size):
    """The four largest connected pieces of the welded mesh among the `leg` vertices, as boolean vertex masks."""
    key = np.round(verts / (size * 1e-5)).astype(np.int64)  # weld vertices that share a position (UV seams)
    weld = np.unique(key, axis=0, return_inverse=True)[1].ravel()
    f = faces[leg[faces].all(1)]
    e = weld[np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])]
    n = int(weld.max()) + 1
    lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]
    lab = np.where(leg, lab[weld], -1)
    ids, cnt = np.unique(lab[lab >= 0], return_counts=True)
    order = np.argsort(-cnt)
    if len(order) < 4 or cnt[order[3]] < 0.3 * cnt[order[0]]:
        raise ValueError(f"expected four legs below the belly line, found pieces of "
                         f"{sorted(cnt.tolist(), reverse=True)[:6]} vertices; legs that touch there merge into one "
                         "piece, so try a larger belly fraction")
    return [lab == ids[i] for i in order[:4]]


def split_legs(verts, faces, cam, belly=0.6):
    """Legs as {back_near, back_far, front_near, front_far} vertex masks: the pieces below `belly` (a fraction of the
    image-space height from the top), front/back by image x (the animal faces +x), near/far by mean rest depth."""
    v = np.asarray(verts.cpu() if torch.is_tensor(verts) else verts, dtype=np.float64)
    with torch.no_grad():
        xy, z = cam.project(torch.as_tensor(v, dtype=cam.R.dtype, device=cam.R.device))
    x, y, z = xy[:, 0].cpu().numpy(), xy[:, 1].cpu().numpy(), z.cpu().numpy()
    size = float((v.max(0) - v.min(0)).max())
    leg = y > y.min() + belly * (y.max() - y.min())
    pieces = sorted(leg_pieces(v, np.asarray(faces), leg, size), key=lambda s: x[s].mean())
    groups = {}
    for pair, two in (("back", pieces[:2]), ("front", pieces[2:])):
        near, far = sorted(two, key=lambda s: z[s].mean())
        groups[f"{pair}_near"], groups[f"{pair}_far"] = near, far
    return groups


def leg_joints(rig, groups):
    """Joints that move the legs: every joint with more than half of its skin weight on one leg, plus the
    unbranched chain above it up to (not including) the first joint with more than one child (hip, shoulder)."""
    V = rig.skin_idx.shape[0]
    W = np.zeros((V, rig.num_joints))
    np.add.at(W, (np.repeat(np.arange(V)[:, None], rig.skin_idx.shape[1], 1), rig.skin_idx.cpu().numpy()),
              rig.skin_w.cpu().numpy())
    mass = np.maximum(W.sum(0), 1e-12)
    children = [[] for _ in rig.parents]
    for j, p in enumerate(rig.parents):
        if p >= 0:
            children[p].append(j)
    out = set()
    for sel in groups.values():
        on = np.where(W[sel].sum(0) / mass > 0.5)[0].tolist()
        out.update(on)
        for j in on:
            p = rig.parents[j]
            while p >= 0 and rig.parents[p] >= 0 and len(children[p]) == 1:
                out.add(p)
                p = rig.parents[p]
    return sorted(out)


def lateral_axis(verts, cam, groups):
    """Unit vector across the body in rest-pose world coordinates: forward (back legs to front legs) x camera up."""
    v = np.asarray(verts, dtype=np.float64)
    front = v[groups["front_near"] | groups["front_far"]].mean(0)
    back = v[groups["back_near"] | groups["back_far"]].mean(0)
    up = cam.R.detach().cpu().numpy()[:, 1].astype(np.float64)  # camera-space y (up) in world coordinates
    f = front - back
    f -= (f @ up) * up
    n = np.cross(f, up)
    return n / np.linalg.norm(n)


def hinge_about(n, theta):
    """Rotation matrices (..., 3, 3) by angle theta (...) about the unit axis n (3,)."""
    c, s = torch.cos(theta)[..., None, None], torch.sin(theta)[..., None, None]
    K = torch.zeros(3, 3, dtype=n.dtype, device=n.device)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -n[2], n[1], n[2], -n[0], -n[1], n[0]
    eye = torch.eye(3, dtype=n.dtype, device=n.device)
    return c * eye + s * K + (1 - c) * torch.outer(n, n)


@torch.no_grad()
def project_to_hinge(r6d, t, joints, n):
    """In place: each listed joint's local rotation becomes the closest (Frobenius) rotation about n, and its local
    translation loses its component along n. r6d: (T, K, 6), t: (T, K, 3), joints: LongTensor, n: (3,)."""
    R = rotation_6d_to_matrix(r6d[:, joints])
    nRn = torch.einsum("i,...ij,j->...", n, R, n)
    a = R.diagonal(dim1=-2, dim2=-1).sum(-1) - nRn
    b = (n[0] * (R[..., 2, 1] - R[..., 1, 2]) + n[1] * (R[..., 0, 2] - R[..., 2, 0])
         + n[2] * (R[..., 1, 0] - R[..., 0, 1]))
    r6d[:, joints] = matrix_to_rotation_6d(hinge_about(n, torch.atan2(b, a)))
    tj = t[:, joints]
    t[:, joints] = tj - (tj @ n)[..., None] * n


def out_of_plane_deg(r6d, n):
    """Angle (degrees) between n and R n for every local rotation: 0 for a pure front-back swing. (..., K)."""
    R = rotation_6d_to_matrix(r6d)
    return torch.rad2deg(torch.arccos(torch.einsum("...ij,j,i->...", R, n, n).clamp(-1, 1)))

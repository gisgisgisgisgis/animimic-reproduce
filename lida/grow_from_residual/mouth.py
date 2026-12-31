"""Which vertices are the lower jaw and which are the upper muzzle. ONLY for reporting and for the controls in compare.py:
the growing itself never sees this. The answer comes from a hand-made rig of the same mesh that has joints named `jaw` and
`head` (--hand_rig)."""
import numpy as np
from scipy.spatial import cKDTree

from resfit import RiggedGLB


def subtree(r):
    """(V, K) skin weight of every joint, and of every joint with all joints below it."""
    n = len(r.parents)
    W = np.zeros((len(r.verts), n))
    np.add.at(W, (np.arange(len(r.verts))[:, None], r.skin_idx), r.skin_w)
    S = W.copy()
    for j in range(n - 1, -1, -1):
        if r.parents[j] >= 0:
            S[:, r.parents[j]] += S[:, j]
    return W, S


class Mouth:
    """lower, upper: masks over D.V; lower_pts, upper_pts: over the track points; jaw_skin, jaw_joint: the hand-made jaw;
    index: vertex of the hand rig that each vertex of D is."""

    def __init__(self, D, hand_rig):
        r = RiggedGLB(hand_rig)
        names = [r.g.nodes[n].name for n in r.joint_nodes]
        W, S = subtree(r)
        jaw, head = names.index("jaw"), names.index("head")
        J = r.rest_joints[jaw]
        L = S[:, jaw] > 0.9
        f = r.verts[L][np.argmax(np.linalg.norm(r.verts[L] - J, axis=1))] - J  # hinge -> tip of the jaw
        n = np.linalg.norm(f)
        f = f / n
        along = (r.verts - J) @ f / n
        L &= along > 0.3
        side = np.cross(f, [0, 1.0, 0])
        side /= np.linalg.norm(side)
        lateral = np.abs((r.verts - J) @ side)
        U = (W[:, head] > 0.9) & (along > 0.3) & (lateral < 1.2 * lateral[L].max())
        gap, i = cKDTree(r._normalize(r.verts)).query(D.V)
        if gap.max() > 1e-3:
            raise ValueError(f"{hand_rig} is not the same mesh (largest gap {gap.max():.4f})")
        self.index, self.lower, self.upper = i, L[i], U[i]
        self.lower_pts, self.upper_pts = (x[D.tri].mean(1) > 0.5 for x in (self.lower, self.upper))
        self.jaw_skin = S[i][:, jaw].astype(np.float32)
        self.jaw_joint = r._normalize(J[None])[0].astype(np.float32)

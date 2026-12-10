"""Whole-body audit of an auto rig (legs, head, tail, ears, trunk: every part), for picking meshes by rig quality.

rig_check.validate only knows legs. This adds checks that hold for any body part, using distances measured inside
the body (shortest paths through the filled voxels of the mesh), so two legs that touch in space stay far apart:

  legs        rig_check.validate: four legs, one foot each, front/hind and left/right pairs, even pairs
  inside      share of joints inside the body
  span        the skeleton reaches both ends of the body (share of the body length its joints cover)
  islands     every bone's skin (vertices where it has the largest weight) is one connected patch on the surface;
              share of vertices outside their bone's largest patch (a leg bone that also owns a patch on the other leg)
  leak        share of vertices whose bone is much farther inside the body than the nearest bone (inner distance)
  sym_joints  skeleton left/right symmetry: median distance from each mirrored joint to the nearest joint
  sym_skin    skin left/right symmetry: share of vertices whose mirror image is driven by the mirror image of its bone
  bend        bend each joint 30 degrees four ways (LBS); worst and median p99 edge stretch around the joint

  python scripts/davis/rig_audit.py <rigged.glb> [...]    (prints one JSON line per rig)
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
import trimesh
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/davis")]
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from rig_check import validate  # noqa: E402

GATES = {"inside": 0.85, "span": 0.6, "islands": 0.04, "leak": 0.04, "sym_joints": 0.08, "bend_p99": 3.0}
# bend: a 30 degree LBS bend stretches 160-270% at its worst joint on every UniRig rig seen so far, good or bad, so it
# only stops gross tears and otherwise ranks.
# The rest mesh stands mid-stride, so left and right legs are not mirror images; symmetry gates only gross errors.


# ---------- geometry shared with densify (inner distances) ----------
class Body:
    """Welded surface, filled voxels and a graph over them for distances inside the body. Units: longest side = 1."""

    def __init__(self, V, F, pitch=1 / 72):
        t = trimesh.Trimesh(V, F, process=False)
        t.merge_vertices()
        self.weld = t  # surface graph
        self.V0_to_w = cKDTree(t.vertices).query(V)[1]
        vg = trimesh.voxel.creation.voxelize(t, pitch).fill()
        self.pts = vg.points.astype(np.float64)
        self.pitch = pitch
        idx = np.round((self.pts - self.pts.min(0)) / pitch).astype(int)
        key = {tuple(k): i for i, k in enumerate(idx)}
        rows, cols, w = [], [], []
        offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]
        for o in offs:
            d = pitch * np.sqrt(sum(x * x for x in o))
            for i, k in enumerate(map(tuple, idx + np.array(o))):
                j = key.get(k)
                if j is not None:
                    rows.append(i), cols.append(j), w.append(d)
        n = len(self.pts)
        self.G = sp.coo_matrix((w + w, (rows + cols, cols + rows)), shape=(n, n)).tocsr()
        self.tree = cKDTree(self.pts)

    def node(self, p):
        return self.tree.query(np.atleast_2d(p))[1]

    def inside(self, p):
        return self.tree.query(np.atleast_2d(p))[0] <= self.pitch * 0.9

    def dist_from(self, P):
        """Inner distance from the nearest of points P to every voxel."""
        return dijkstra(self.G, directed=False, indices=np.unique(self.node(P)), min_only=True)


def bone_points(J, parents, j, step):
    """Points of the bone that joint j moves: from j to each of its children (j alone for a leaf). A vertex skinned to
    joint j follows j's frame, which carries the segment j -> child."""
    kids = [k for k, p in enumerate(parents) if p == j]
    pts = [J[j][None]]
    for k in kids:
        n = max(2, int(np.linalg.norm(J[k] - J[j]) / step) + 1)
        pts.append(J[j] + (J[k] - J[j]) * np.linspace(0, 1, n)[:, None])
    return np.concatenate(pts)


def body_axes(V):
    p = V[:, [0, 2]] - V[:, [0, 2]].mean(0)
    _, e = np.linalg.eigh(p.T @ p)
    long = np.array([e[0, 1], 0, e[1, 1]])
    lat = np.array([e[0, 0], 0, e[1, 0]])
    # sagittal plane: lateral offset that best maps the surface onto itself
    t = cKDTree(V)
    s0 = V @ lat
    best = min(np.linspace(np.median(s0) - 0.05, np.median(s0) + 0.05, 21),
               key=lambda c: t.query(V - 2 * ((V @ lat) - c)[:, None] * lat)[0].mean())
    return long, lat, float(best)


def mirror(X, lat, c):
    return X - 2 * ((X @ lat) - c)[..., None] * lat


# ---------- audit ----------
def audit(path):
    g = RiggedGLB(path)
    mesh, rig = g.mesh(), g.rig()
    V = mesh.verts.numpy().astype(np.float64)
    F = mesh.faces.numpy()
    J = rig.joints.numpy().astype(np.float64)
    par = list(rig.parents)
    W = np.zeros((len(V), len(par)))
    np.add.at(W, (np.repeat(np.arange(len(V)), rig.skin_idx.shape[1]), rig.skin_idx.numpy().ravel()),
              rig.skin_w.numpy().ravel())
    dom = W.argmax(1)
    out = {"glb": str(path), "joints": len(par)}

    r = validate(SimpleNamespace(mesh=mesh, rig=rig))
    out |= {"legs_ok": bool(r["ok"]), "legs": len(r["limbs"]), "legs_why": r["why"]}

    B = Body(V, F)
    long, lat, c = body_axes(V)
    span_body = np.ptp(V @ long)
    out["inside"] = round(float(B.inside(J).mean()), 3)
    out["span"] = round(float(np.ptp(J @ long) / span_body), 3)

    # islands, on the welded surface
    wv = B.weld
    wdom = np.zeros(len(wv.vertices), int)
    wdom[B.V0_to_w] = dom
    e = wv.edges_unique
    off = 0
    for b in np.unique(wdom):
        m = wdom == b
        keep = e[m[e[:, 0]] & m[e[:, 1]]]
        n = int(m.sum())
        if n < 10:
            continue
        ids = np.flatnonzero(m)
        loc = {v: i for i, v in enumerate(ids)}
        A = sp.coo_matrix((np.ones(len(keep)), ([loc[v] for v in keep[:, 0]], [loc[v] for v in keep[:, 1]])),
                          shape=(n, n))
        _, lab = connected_components(A, directed=False)
        off += n - np.bincount(lab).max()
    out["islands"] = round(off / len(wv.vertices), 4)

    # leak: inner distance to own bone vs nearest bone
    step = B.pitch
    vn = B.node(V)
    per_bone = {}
    for b in np.unique(dom):
        per_bone[b] = B.dist_from(bone_points(J, par, b, step))[vn]
    near = np.min(np.stack([per_bone[b] for b in per_bone]), 0)
    own = np.array([per_bone[b][i] for i, b in enumerate(dom)])
    gap = own - near
    out["leak"] = round(float((gap > 0.08).mean()), 4)

    # symmetry
    Jm = mirror(J, lat, c)
    out["sym_joints"] = round(float(np.median(cKDTree(J).query(Jm)[0]) / span_body), 4)
    jmap = cKDTree(J).query(Jm)[1]
    vm = cKDTree(V).query(mirror(V, lat, c))[1]
    out["sym_skin"] = round(float((dom[vm] == jmap[dom]).mean()), 3)

    # bend test
    out |= bend(V, wv, B.V0_to_w, J, par, W, hips={ch[0] for ch in r["limbs"]})

    # verdict
    why = [] if r["ok"] else ["legs: " + "; ".join(r["why"])]
    if out["inside"] < GATES["inside"]:
        why.append(f"joints outside the body ({out['inside']:.2f} inside)")
    if out["span"] < GATES["span"]:
        why.append(f"skeleton covers {out['span']:.2f} of the body length")
    if out["islands"] > GATES["islands"]:
        why.append(f"bone skins split into pieces ({out['islands']:.3f} of vertices)")
    if out["leak"] > GATES["leak"]:
        why.append(f"skin leaks to far bones ({out['leak']:.3f} of vertices)")
    if out["sym_joints"] > GATES["sym_joints"]:
        why.append(f"skeleton not left/right symmetric ({out['sym_joints']:.3f})")
    if out["bend_p99"] > GATES["bend_p99"]:
        why.append(f"bending a joint tears the surface (p99 {out['bend_p99']:.2f})")
    out["ok"] = not why
    out["why"] = why
    # quality in [0, 1], higher is better, for ranking rigs that pass
    out["quality"] = round(float(np.mean([
        1 - min(out["islands"] / GATES["islands"], 1), 1 - min(out["leak"] / GATES["leak"], 1),
        1 - min(out["sym_joints"] / GATES["sym_joints"], 1), out["sym_skin"],
        1 - min(out["bend_p99"] / GATES["bend_p99"], 1)])), 4)
    return out


def rot(axis, ang):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def bend(V, wv, to_w, J, par, W, hips=(), ang=np.radians(30), radius=0.12):
    """Rotate each joint's subtree about the joint, four ways; LBS; p99 of edge stretch within `radius` of the joint
    (far from the joint every vertex moves almost rigidly with its bone; the lever arm would swamp the measure)."""
    kids = {j: [] for j in range(len(par))}
    for j, p in enumerate(par):
        if p >= 0:
            kids[p].append(j)
    sub = {}
    for j in reversed(range(len(par))):
        sub[j] = {j} | set().union(*[sub[k] for k in kids[j]]) if kids[j] else {j}
    E = wv.edges_unique
    Vw = np.zeros((len(wv.vertices), 3))
    Ww = np.zeros((len(wv.vertices), W.shape[1]))
    Vw[to_w] = V
    Ww[to_w] = W
    L0 = np.linalg.norm(Vw[E[:, 0]] - Vw[E[:, 1]], axis=1)
    L0 = np.maximum(L0, np.median(L0))  # welded seams leave near-zero edges; measure change against a normal edge
    res = []
    for j in range(len(par)):
        if par[j] < 0 or not kids[j]:
            continue
        d = J[kids[j][0]] - J[j]
        if np.linalg.norm(d) < 1e-6:
            continue
        a1 = np.cross(d, [0, 1, 0]) if abs(d[1]) < 0.9 * np.linalg.norm(d) else np.cross(d, [1, 0, 0])
        a2 = np.cross(d, a1)
        w = Ww[:, sorted(sub[j])].sum(1)  # a rotation of joint j's frame moves j and everything below it
        region = (w > 0.02) & (w < 0.98) & (np.linalg.norm(Vw - J[j], axis=1) < radius)
        er = region[E[:, 0]] | region[E[:, 1]]
        if er.sum() < 20:
            continue
        worst = 0.0
        for ax in (a1, -a1, a2, -a2):
            R = rot(ax, ang)
            moved = (Vw - J[j]) @ R.T + J[j]
            P = (1 - w)[:, None] * Vw + w[:, None] * moved
            L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
            worst = max(worst, float(np.percentile(np.abs(L[er] / L0[er] - 1), 99)))
        res.append((worst, j))
    if not res:
        return {"bend_p99": 0.0, "bend_med": 0.0, "bend_worst_joint": -1, "hip_p99": 0.0}
    hip = [w for w, j in res if j in hips]
    res.sort()
    return {"bend_p99": round(res[-1][0], 3), "bend_med": round(float(np.median([r[0] for r in res])), 3),
            "bend_worst_joint": res[-1][1], "hip_p99": round(max(hip), 3) if hip else None}


def main():
    with torch.no_grad():
        for p in sys.argv[1:]:
            print(json.dumps(audit(p), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

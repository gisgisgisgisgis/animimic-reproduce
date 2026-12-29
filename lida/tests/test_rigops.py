"""Body distances on a voxel "table": a slab with two legs close together. Straight-line distance between the feet is
the small gap; along the surface or through the body it goes up one leg and down the other."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from animamimic.rigops.distance import inbody_graph, surface_graph  # noqa: E402

CUBE_TETS = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]  # Kuhn split


def table(h=0.1):
    """Voxels of size h: a slab 1.0 x 0.2 x 0.2 on top of two legs 0.2 x 0.8 x 0.2, 0.2 apart in x."""
    occ = set()
    nx, ny, nz = int(1.0 / h), int(1.0 / h), int(0.2 / h)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                x = (i + 0.5) * h
                top = j * h >= 0.8
                leg = (0.2 <= x < 0.4) or (0.6 <= x < 0.8)
                if top or leg:
                    occ.add((i, j, k))
    vid, verts, tets = {}, [], []

    def v(p):
        if p not in vid:
            vid[p] = len(verts)
            verts.append(np.array(p, float) * h)
        return vid[p]
    for i, j, k in occ:
        c = [v((i + a, j + b, k + cc)) for a in (0, 1) for b in (0, 1) for cc in (0, 1)]
        # corner index = 4a + 2b + c, matching CUBE_TETS
        tets += [tuple(c[n] for n in t) for t in CUBE_TETS]
    verts, tets = np.array(verts), np.array(tets)
    # boundary faces of the tet mesh = the surface
    faces = np.concatenate([np.sort(tets[:, f], 1) for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))])
    uniq, cnt = np.unique(faces, axis=0, return_counts=True)
    return verts, tets, uniq[cnt == 1]


def test_graph_distances_follow_the_body():
    verts, tets, faces = table()
    a, b = np.array([0.35, 0.05, 0.1]), np.array([0.65, 0.05, 0.1])  # bottoms of the two legs
    straight = np.linalg.norm(a - b)
    for g in (inbody_graph(verts, tets), surface_graph(verts, faces)):
        d = g.from_nodes(g.place([a]))[g.place([b])[0]]
        assert d > 1.5 and d > 4 * straight, (d, straight)  # up ~0.75, across 0.3, down ~0.75
        assert np.isfinite(d)
    gi = inbody_graph(verts, tets)
    top = np.array([0.5, 0.9, 0.1])
    straight = np.linalg.norm(top - a)  # inside one convex-ish part the path is close to straight
    assert gi.from_nodes(gi.place([top]))[gi.place([a])[0]] < 1.25 * straight


def test_inbody_dual_graph_links_face_neighbours_only():
    verts, tets, _ = table()
    g = inbody_graph(verts, tets, link="face")
    deg = np.diff(g.adj.indptr)
    assert deg.max() <= 4 and deg.min() >= 1

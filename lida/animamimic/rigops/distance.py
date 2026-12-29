"""Distances on the body for growing a rig: straight line (euclid), along the surface (geodesic) or through the inside
of the body (inbody).

Straight-line distance jumps across gaps: the belly is close to a leg, one leg is close to the other, the snout is
close to a front leg when the head is down. Growing a rig by it puts joints where two body parts touch and hangs new
joints from the wrong part. The two graph distances only go where the body goes.

  geodesic  shortest path over the welded surface mesh (edges weighted by length); a point inside the body is placed
            at its nearest surface vertex.
  inbody    shortest path over the tetrahedra's dual graph (centroids, linked when two tets share a face), so the
            path stays inside the volume; a point is placed at its nearest centroid.

Both are `BodyGraph`s: nodes with positions, `place(points)` -> node per point, and `from_nodes(nodes, limit)` ->
distance from the nearest of those nodes to every node (multi-source Dijkstra).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


class BodyGraph:
    def __init__(self, pos, edges):
        self.pos = np.asarray(pos, np.float64)
        e = np.asarray(edges, np.int64)
        w = np.linalg.norm(self.pos[e[:, 0]] - self.pos[e[:, 1]], axis=1)
        n = len(self.pos)
        self.adj = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        self.tree = cKDTree(self.pos)

    def place(self, points):
        return self.tree.query(np.asarray(points, np.float64))[1]

    def from_nodes(self, nodes, limit=np.inf):
        nodes = np.unique(np.asarray(nodes, np.int64))
        return dijkstra(self.adj, directed=False, indices=nodes, min_only=True, limit=limit)


def surface_graph(verts, faces, weld_tol=1e-6):
    """Surface mesh as a graph; vertices that share a position (UV seams) are one node."""
    v = np.asarray(verts, np.float64)
    size = float(np.ptp(v, axis=0).max())
    key = np.round(v / (size * weld_tol)).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    pos = np.zeros((len(uniq), 3))
    np.add.at(pos, inv, v)
    pos /= np.bincount(inv, minlength=len(uniq))[:, None]
    f = inv[np.asarray(faces, np.int64)]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = e[e[:, 0] != e[:, 1]]
    e = np.unique(np.sort(e, axis=1), axis=0)
    return BodyGraph(pos, e)


def inbody_graph(tet_verts, tets, link="vertex"):
    """Tets as a graph: one node per tet at its centroid. link=face joins tets that share a face (the dual graph;
    paths zigzag, about 1.3-1.5x the straight length inside a convex part), link=vertex joins tets that share a
    vertex (more edges, paths within a few percent of straight). Either way a path only steps between touching tets,
    so it stays inside the body."""
    tv, t = np.asarray(tet_verts, np.float64), np.asarray(tets, np.int64)
    cent = tv[t].mean(1)
    if link == "face":
        faces = np.concatenate([np.sort(t[:, list(f)], axis=1) for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))])
        owner = np.tile(np.arange(len(t)), 4)
        order = np.lexsort(faces.T[::-1])
        fs, os_ = faces[order], owner[order]
        same = (fs[1:] == fs[:-1]).all(1)
        return BodyGraph(cent, np.stack([os_[:-1][same], os_[1:][same]], 1))
    if link != "vertex":
        raise ValueError(link)
    inc = sp.coo_matrix((np.ones(t.size), (np.repeat(np.arange(len(t)), 4), t.ravel())), shape=(len(t), len(tv))).tocsr()
    share = (inc @ inc.T).tocoo()
    keep = share.row < share.col
    return BodyGraph(cent, np.stack([share.row[keep], share.col[keep]], 1))


def make_metric(name, tet_verts=None, tets=None, surf_verts=None, surf_faces=None):
    if name == "inbody":
        return inbody_graph(tet_verts, tets)
    if name == "geodesic":
        return surface_graph(surf_verts, surf_faces)
    raise ValueError(f"metric {name!r}: euclid, geodesic or inbody")

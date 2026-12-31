"""Where does the residual persist? Track points that stay far from the video, grouped along the surface."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

PX = 4.0  # a point counts when it is at least this far off (px of the 512 picture) ...
SHARE = 0.3  # ... in at least this share of the frames; a flick in 2 of 32 frames does not count


def persistent(res):
    """(N,) the residual each point reaches in at least SHARE of its visible frames (0 if seen in fewer than 8)."""
    return np.nanquantile(np.where(np.isfinite(res).sum(0) >= 8, res, 0), 1 - SHARE, axis=0)


def edge_graph(D):
    e = D.edges
    d = np.linalg.norm(D.V[e[:, 0]] - D.V[e[:, 1]], axis=1)
    return coo_matrix((np.r_[d, d], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(D.V),) * 2).tocsr()


def patches(D, res, px=PX, join=0.03, least=8):
    """-> (persistent residual per point, list of patches, worst first).

    Points closer than `join` along the surface (3% of the body) belong together; fewer than `least` points are noise.
    """
    p = persistent(res)
    s = np.where(p >= px)[0]
    if len(s) == 0:
        return p, []
    near = D.tri.numpy()[s, D.bary[s].argmax(1).numpy()]
    d = dijkstra(edge_graph(D), indices=near, limit=join)[:, near]
    n, label = connected_components(d < join, directed=False)
    found = [s[label == k] for k in range(n)]
    return p, sorted([g for g in found if len(g) >= least], key=lambda g: -p[g].sum())

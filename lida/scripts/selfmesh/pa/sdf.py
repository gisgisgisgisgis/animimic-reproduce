"""
Signed distance fields in numpy: primitives, smooth union, grid evaluation,
surface-nets meshing and Newton projection onto the exact zero set.

Everything here is pure math (numpy only) so it runs inside Blender's Python
and in a plain interpreter alike.
"""
import numpy as np


# ---------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------
class Prim:
    """One additive primitive.

    kind  : "ellipsoid" | "rcone"
    bone  : name of the bone that owns it (drives skinning)
    group : "torso" | "limbs" | "head" | "tail"  (stage-1 colouring)
    k     : smooth-union radius used when this primitive is blended in
    ellipsoid: c (centre), r (3 radii), R (3x3 rotation, columns = local axes)
    rcone    : a, b (end centres), ra, rb (end radii)
    """
    __slots__ = ("kind", "bone", "group", "k", "c", "r", "R", "a", "b", "ra", "rb", "tag")

    def __init__(self, kind, bone, group, k=0.02, tag=""):
        self.kind, self.bone, self.group, self.k, self.tag = kind, bone, group, k, tag
        self.c = self.r = self.R = self.a = self.b = None
        self.ra = self.rb = 0.0

    # axis-aligned bounds in world space
    def aabb(self):
        if self.kind == "ellipsoid":
            ext = np.abs(self.R) @ self.r
            return self.c - ext, self.c + ext
        lo = np.minimum(self.a - self.ra, self.b - self.rb)
        hi = np.maximum(self.a + self.ra, self.b + self.rb)
        return lo, hi

    def eval(self, p):
        """p: (N,3) -> (N,) signed distance."""
        if self.kind == "ellipsoid":
            return sd_ellipsoid(p, self.c, self.r, self.R)
        return sd_round_cone(p, self.a, self.b, self.ra, self.rb)


def ellipsoid(c, r, bone, group, k=0.02, R=None, tag=""):
    pr = Prim("ellipsoid", bone, group, k, tag)
    pr.c = np.asarray(c, float)
    pr.r = np.asarray(r, float)
    pr.R = np.eye(3) if R is None else np.asarray(R, float)
    return pr


def rcone(a, b, ra, rb, bone, group, k=0.02, tag=""):
    pr = Prim("rcone", bone, group, k, tag)
    pr.a, pr.b = np.asarray(a, float), np.asarray(b, float)
    pr.ra, pr.rb = float(ra), float(rb)
    return pr


def sd_ellipsoid(p, c, r, R):
    # Inigo Quilez' bound: k0 * (k0 - 1) / k1, exact on the surface
    q = (p - c) @ R
    k0 = np.linalg.norm(q / r, axis=1)
    k1 = np.linalg.norm(q / (r * r), axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def sd_round_cone(p, a, b, r1, r2):
    # Inigo Quilez' exact round cone between two spheres
    ba = b - a
    l2 = float(ba @ ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = p - a
    y = pa @ ba
    z = y - l2
    xv = pa * l2 - np.outer(y, ba)
    x2 = np.einsum("ij,ij->i", xv, xv)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    out = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1
    m1 = np.sign(z) * a2 * z2 > k
    m2 = np.sign(y) * a2 * y2 < k
    out = np.where(m1, np.sqrt(x2 + z2) * il2 - r2, out)
    out = np.where(m2 & ~m1, np.sqrt(x2 + y2) * il2 - r1, out)
    return out


def smin(a, b, k):
    """Polynomial smooth minimum (k is the blend radius, k=0 -> hard min)."""
    if k <= 0.0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


# ---------------------------------------------------------------------------
# field evaluation
# ---------------------------------------------------------------------------
def eval_points(prims, p, blend=1.0):
    """Exact field at arbitrary points (used for projection & skinning)."""
    d = np.full(len(p), 1e3)
    for pr in prims:
        d = smin(d, pr.eval(p), pr.k * blend)
    return d


def make_grid(prims, voxel, pad=0.04):
    los, his = zip(*(pr.aabb() for pr in prims))
    lo = np.min(los, axis=0) - pad
    hi = np.max(his, axis=0) + pad
    n = np.ceil((hi - lo) / voxel).astype(int) + 1
    return lo, n


def eval_grid(prims, lo, n, voxel, blend=1.0):
    """Evaluate the smooth union on a regular grid, touching only each
    primitive's (blend-padded) bounding box.  Returns F with shape n."""
    F = np.full(tuple(n), 1e3, dtype=np.float64)
    for pr in prims:
        k = pr.k * blend
        a, b = pr.aabb()
        i0 = np.maximum(np.floor((a - k - 2 * voxel - lo) / voxel).astype(int), 0)
        i1 = np.minimum(np.ceil((b + k + 2 * voxel - lo) / voxel).astype(int) + 1, n)
        if np.any(i1 <= i0):
            continue
        xs = lo[0] + voxel * np.arange(i0[0], i1[0])
        ys = lo[1] + voxel * np.arange(i0[1], i1[1])
        zs = lo[2] + voxel * np.arange(i0[2], i1[2])
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        d = pr.eval(P).reshape(X.shape)
        sl = (slice(i0[0], i1[0]), slice(i0[1], i1[1]), slice(i0[2], i1[2]))
        F[sl] = smin(F[sl], d, k)
    return F


# ---------------------------------------------------------------------------
# surface nets
# ---------------------------------------------------------------------------
_CORNERS = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)])
_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8)
          if np.abs(_CORNERS[a] - _CORNERS[b]).sum() == 1]


def surface_nets(F, lo, voxel):
    """Naive surface nets: one vertex per sign-changing cell (at the mean of
    its edge crossings), one quad per sign-changing grid edge.
    Returns verts (V,3) float, quads (Q,4) int (outward facing for d<0 inside)."""
    nx, ny, nz = F.shape
    inside = F < 0.0
    # cell corner values
    cv = [F[c[0]:nx - 1 + c[0], c[1]:ny - 1 + c[1], c[2]:nz - 1 + c[2]] for c in _CORNERS]
    ci = [v < 0 for v in cv]
    any_in = np.zeros_like(ci[0])
    all_in = np.ones_like(ci[0])
    for m in ci:
        any_in |= m
        all_in &= m
    active = any_in & ~all_in
    idx = np.argwhere(active)
    vid = -np.ones(active.shape, dtype=np.int64)
    vid[active] = np.arange(len(idx))
    acc = np.zeros((len(idx), 3))
    cnt = np.zeros(len(idx))
    cvals = [v[active] for v in cv]
    for a, b in _EDGES:
        va, vb = cvals[a], cvals[b]
        m = (va < 0) != (vb < 0)
        t = va[m] / (va[m] - vb[m])
        pa = _CORNERS[a].astype(float)
        pb = _CORNERS[b].astype(float)
        acc[m] += pa + np.outer(t, pb - pa)
        cnt[m] += 1
    verts = lo + voxel * (idx + acc / cnt[:, None])

    quads = []
    # x-edges: between (i,j,k) and (i+1,j,k); cells (i, j-1..j, k-1..k)
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        e_in0 = inside[tuple(sl0)]
        e_in1 = inside[tuple(sl1)]
        flip = e_in0 & ~e_in1          # inside -> outside along +axis
        cross = e_in0 != e_in1
        # the two other axes must be interior (>=1)
        u, v = [ax for ax in range(3) if ax != axis]
        E = np.argwhere(cross)
        E = E[(E[:, u] >= 1) & (E[:, v] >= 1) & (E[:, u] < F.shape[u] - 1) & (E[:, v] < F.shape[v] - 1)]
        if len(E) == 0:
            continue
        f = flip[tuple(E.T)]

        def cell(du, dv):
            c = E.copy()
            c[:, u] -= du
            c[:, v] -= dv
            return vid[tuple(c.T)]
        c00, c10, c11, c01 = cell(1, 1), cell(0, 1), cell(0, 0), cell(1, 0)
        q = np.stack([c00, c10, c11, c01], 1)
        # orientation: normal along +axis when inside->outside
        q = np.where(f[:, None], q, q[:, ::-1])
        # (u,v,axis) right-handed?  axis order x->(y,z), y->(x,z) needs flip
        if axis == 1:
            q = q[:, ::-1]
        quads.append(q)
    quads = np.concatenate(quads, 0)
    quads = quads[(quads >= 0).all(1)]
    return verts, quads


def gradient(prims, p, blend=1.0, h=1e-4):
    g = np.zeros_like(p)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        g[:, i] = eval_points(prims, p + e, blend) - eval_points(prims, p - e, blend)
    return g / (2 * h)


def project(prims, verts, blend=1.0, iters=3):
    """Newton steps onto the exact zero set: v -= d * g / |g|^2."""
    v = verts.copy()
    for _ in range(iters):
        d = eval_points(prims, v, blend)
        g = gradient(prims, v, blend)
        gg = np.maximum(np.einsum("ij,ij->i", g, g), 1e-6)
        step = (d / gg)[:, None] * g
        # never move more than half a voxel-ish per step
        n = np.linalg.norm(step, axis=1, keepdims=True)
        step *= np.minimum(1.0, 0.01 / np.maximum(n, 1e-12))
        v -= step
    return v


def relax(verts, quads, iters=2, lam=0.5):
    """Light umbrella smoothing to even out surface-nets vertex spacing."""
    V = len(verts)
    a = quads.ravel()
    b = np.roll(quads, -1, axis=1).ravel()
    i = np.concatenate([a, b])
    j = np.concatenate([b, a])
    deg = np.bincount(i, minlength=V).astype(float)
    v = verts.copy()
    for _ in range(iters):
        s = np.zeros_like(v)
        np.add.at(s, i, v[j])
        v = v + lam * (s / np.maximum(deg, 1)[:, None] - v)
    return v


def mesh_field(prims, voxel, blend=1.0, smooth_iters=2, proj_iters=3):
    lo, n = make_grid(prims, voxel)
    F = eval_grid(prims, lo, n, voxel, blend)
    verts, quads = surface_nets(F, lo, voxel)
    if smooth_iters:
        verts = relax(verts, quads, smooth_iters)
    if proj_iters:
        verts = project(prims, verts, blend, proj_iters)
    return verts, quads


def triangles(quads, verts):
    """Split quads along the shorter diagonal."""
    d02 = np.linalg.norm(verts[quads[:, 0]] - verts[quads[:, 2]], axis=1)
    d13 = np.linalg.norm(verts[quads[:, 1]] - verts[quads[:, 3]], axis=1)
    use02 = d02 <= d13
    t1 = np.where(use02[:, None], quads[:, [0, 1, 2]], quads[:, [0, 1, 3]])
    t2 = np.where(use02[:, None], quads[:, [0, 2, 3]], quads[:, [1, 2, 3]])
    return np.concatenate([t1, t2], 0)

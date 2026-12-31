"""Turn one patch of persistent residual into a joint. Only the video's tracks, the mesh and the current fit are used.

1 parent   the lowest joint above every joint that carries the patch's skin (those with 80% of it)
2 motion   per frame, the rigid turn + shift, on top of the parent's motion, that brings the patch onto its tracks
3 joint    the axis all those turns share. Turning about any point of the axis is the same motion, so the joint goes to the
           point of the axis inside the body part the patch belongs to; if the axis misses that part, to the point of the
           part that explains the motion best
4 skin     per track point, the share m of the new motion that best explains its residual (closed form); spread over the
           mesh along the surface and straight through the body, so the side the camera never sees gets a value too
5 refit    everything; steps 2-5 run twice, the second time with the cleaner patch
"""
import fast_simplification
import numpy as np
import torch
import trimesh
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from resfit import Model, fit, pose_all, project_tracks
from animamimic.rig import IDENTITY_6D, forward_kinematics, rotation_6d_to_matrix


# ---------------------------------------------------------------- geometry

def raycast(V, F, o, d, chunk=400):
    """All-triangle ray test. -> per ray: distance to the nearest hit, its triangle, number of hits."""
    V, o, d = (torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in (V, o, d))
    F = torch.as_tensor(F)
    a = V[F[:, 0]]
    e1, e2 = V[F[:, 1]] - a, V[F[:, 2]] - a
    n = torch.cross(e1, e2, dim=1)
    na = (n * a).sum(1)
    d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    dn = d11 * d22 - d12 * d12
    dist, tri, count = [], [], []
    for i in range(0, len(o), chunk):
        O, Q = o[i:i + chunk], d[i:i + chunk]
        det = -(Q @ n.T)
        t = (O @ n.T - na) / torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
        h = O[:, None] + t[..., None] * Q[:, None] - a[None]
        h1, h2 = (h * e1).sum(-1), (h * e2).sum(-1)
        u, v = (d22 * h1 - d12 * h2) / dn, (d11 * h2 - d12 * h1) / dn
        ok = (t > 1e-6) & (u >= 0) & (v >= 0) & (u + v <= 1)
        m, k = torch.where(ok, t, torch.full_like(t, np.inf)).min(1)
        dist.append(m)
        tri.append(k)
        count.append(ok.sum(1))
    return torch.cat(dist).numpy(), torch.cat(tri).numpy(), torch.cat(count).numpy()


def winding(V, F, P, chunk=256):
    """Generalised winding number of the points P: about 1 inside the body, about 0 outside; small holes do not matter."""
    V = torch.as_tensor(np.asarray(V), dtype=torch.float32)
    P = torch.as_tensor(np.asarray(P), dtype=torch.float32).reshape(-1, 3)
    T, out = V[torch.as_tensor(np.asarray(F).astype(np.int64))], []
    for i in range(0, len(P), chunk):
        a, b, c = (T[None, :, k] - P[i:i + chunk, None] for k in range(3))
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        num = (a * torch.cross(b, c, dim=-1)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        out.append((2 * torch.atan2(num, den)).sum(1) / (4 * np.pi))
    return torch.cat(out).abs().numpy()


def inside_points(D, step=0.02):
    """Grid of points inside the body (found on a lighter copy of the mesh)."""
    if not hasattr(D, "_inside"):
        v, f = fast_simplification.simplify(D.V.astype(np.float32), D.F.astype(np.int32), target_reduction=1 - 5000 / len(D.F))
        axes = [np.arange(a + step / 2, b, step) for a, b in zip(D.V.min(0), D.V.max(0))]
        G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        D._inside = G[winding(v, f, G) > 0.5].astype(float)
    return D._inside


def body_graph(D):
    """Laplacian of the surface edges plus a link from vertices straight through the body to the other side."""
    if not hasattr(D, "_laplacian"):
        n = trimesh.Trimesh(D.V, D.F, process=False).vertex_normals
        ray = np.random.default_rng(0).choice(len(D.V), min(7000, len(D.V)), replace=False)
        t, tri, _ = raycast(D.V, D.F, D.V[ray] - n[ray] * 1e-4, -n[ray])
        hit = np.isfinite(t)
        ray, t, tri = ray[hit], t[hit], tri[hit]
        end = D.V[ray] - n[ray] * t[:, None]
        far = D.F[tri, np.argmin(np.linalg.norm(D.V[D.F[tri]] - end[:, None], axis=-1), 1)]
        e = np.r_[D.edges, np.c_[ray, far]]
        e = e[e[:, 0] != e[:, 1]]
        d = np.linalg.norm(D.V[e[:, 0]] - D.V[e[:, 1]], axis=1)
        h = np.median(d[:len(D.edges)])
        w = h / np.maximum(d, 0.3 * h)  # strength ~ 1 / length
        w[len(D.edges):] *= 0.15
        A = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(D.V),) * 2).tocsr()
        D._laplacian = diags(np.asarray(A.sum(1)).ravel()) - A
    return D._laplacian


# ---------------------------------------------------------------- 1 parent

def carriers(w):
    """The joints that together carry at least 80% of the weight w, heaviest first."""
    o = np.argsort(-w)
    return o[:int((np.cumsum(w[o]) < 0.8 * w.sum()).sum()) + 1]


def parent_of(parents, w):
    """Lowest joint above all carriers of w."""
    up = []
    for j in carriers(w):
        chain = [int(j)]
        while parents[chain[-1]] >= 0:
            chain.append(parents[chain[-1]])
        up.append(chain[::-1])
    k = 0
    while all(len(c) > k for c in up) and len({c[k] for c in up}) == 1:
        k += 1
    return up[0][k - 1]


def patch_weight(D, W, S):
    """(K,) mean skin weight of the track points S."""
    return np.einsum("nk,nkj->j", D.bary[S].numpy(), W[D.tri[S].numpy()]) / len(S)


# ---------------------------------------------------------------- 2 motion

def rigid_motion(D, S, Rp, tp, c, iters=800):
    """Per frame R, s with posed = parent(R (X - c) + c + s): tracks + depth + a light temporal smoothness."""
    centre = torch.tensor(c)
    X = D.X[S] - centre
    q = torch.tensor(IDENTITY_6D).repeat(D.T, 1).requires_grad_(True)
    s = torch.zeros(D.T, 3, requires_grad=True)
    rates = (0.02, 0.003)
    opt = torch.optim.Adam([dict(params=[p], lr=lr) for p, lr in zip((q, s), rates)])
    V = D.vis[:, S].float()
    for it in range(iters):
        for g, lr in zip(opt.param_groups, rates):
            g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * it / iters)) + 1e-5
        P = X @ rotation_6d_to_matrix(q).transpose(1, 2) + centre + s[:, None]
        xy, z = D.cam.project(P @ Rp.transpose(1, 2) + tp[:, None])
        e = (xy - D.xy[:, S]).norm(dim=-1)
        L = (10 * (e * V).sum() / V.sum() / D.cam.image_size + ((z - D.z[:, S]).abs() * V).sum() / V.sum()
             + 0.05 * ((q[2:] - 2 * q[1:-1] + q[:-2]) ** 2).sum(1).mean()
             + 5 * ((s[2:] - 2 * s[1:-1] + s[:-2]) ** 2).sum(1).mean() + 2 * (s ** 2).sum(1).mean())
        opt.zero_grad()
        L.backward()
        opt.step()
    return rotation_6d_to_matrix(q).detach().numpy().astype(float), s.detach().numpy().astype(float), float((e * V).sum() / V.sum())


# ---------------------------------------------------------------- 3 joint

def hinge(D, R, s, c):
    """The point p that all motions leave in place, (I - R)(p - c) = s, and the axis = the direction those equations say
    least about. If p lies in the body it is moved along the axis to the middle of the body."""
    A = np.concatenate([np.eye(3) - r for r in R])
    U, w, Vt = np.linalg.svd(A, full_matrices=False)
    y = U.T @ s.reshape(-1)
    keep = w > 0.2 * w[0]
    p, axis = c + Vt[keep].T @ (y[keep] / w[keep]), Vt[-1]
    t, _, hits = raycast(D.V, D.F, [p, p], [axis, -axis])
    if (hits % 2 == 1).all():
        p = p + axis * (t[0] - t[1]) / 2
    return p, axis


def own_part(D, S):
    """-> test for points: do they lie in the part of the original rig that the patch belongs to (the joints that carry
    the patch, and their parent)?"""
    w = patch_weight(D, D.W, S)
    own = sorted({*carriers(w).tolist(), parent_of(D.parents, w)})
    tree = cKDTree(D.V)
    return lambda P: D.W[tree.query(np.atleast_2d(P), 40)[1]].mean(1)[:, own].sum(1) > 0.5


def place(D, R, s, c, p, axis, in_part):
    """Move the joint along its axis into its own body part; if the axis misses the part, to the point of the part that
    explains the motion best. -> point, how, share of the body length the motion about it leaves unexplained (before, after)"""
    def unexplained(P):
        return np.sqrt(((np.einsum("tij,nj->nti", np.eye(3) - R, np.atleast_2d(P) - c) - s) ** 2).sum(-1).mean(1))

    def good(P):
        return (winding(D.V, D.F, P) > 0.5) & in_part(P)

    if good(p)[0]:
        q, how = p, "already in its part"
    else:
        t = np.arange(-1.5, 1.5, 0.005)
        cut = np.flatnonzero(np.diff(np.r_[0, good(p + t[:, None] * axis).astype(int), 0]))
        runs = [(t[a], t[b - 1]) for a, b in zip(cut[::2], cut[1::2])]
        if runs:
            a, b = min(runs, key=lambda g: max(g[0], -g[1], 0))  # the stretch of the axis nearest to p
            q, how = p + axis * (a + b) / 2, "slid along the axis"
        else:
            G = inside_points(D)
            G = G[in_part(G)]
            q, how = G[unexplained(G).argmin()], "axis misses the part, best point in it"
    return q, how, [round(float(unexplained(x)[0]) * 100, 2) for x in (p, q)]


# ---------------------------------------------------------------- 4 skin

def skin_share(D, old, new, stiff=0.3):
    """m per track point = argmin sum_t |old + m (new - old) - seen|^2, then the smooth field on the mesh closest to those.
    -> m per vertex, m per track point, confidence per track point"""
    d, y, V = new - old, D.xy.numpy() - old, D.vis.numpy()
    den = ((d ** 2).sum(-1) * V).sum(0)
    mt = np.clip(((d * y).sum(-1) * V).sum(0) / np.maximum(den, 1e-6), 0, 1)
    conf = np.sqrt(den / np.maximum(V.sum(0), 1))
    conf = np.minimum(conf / 4.0, 1) ** 2  # a point the two motions move less than 4 px apart says little
    N = np.arange(len(mt))
    B = coo_matrix((D.bary.numpy().ravel(), (np.repeat(N, 3), D.tri.numpy().ravel())), shape=(len(mt), len(D.V))).tocsr()
    H = B.T @ diags(conf) @ B + stiff * body_graph(D) + 1e-7 * diags(np.ones(len(D.V)))
    x = spsolve(H.tocsc(), B.T @ (conf * mt))
    return np.clip((np.clip(x, 0, 1) - 0.1) / 0.8, 0, 1).astype(np.float32), mt, conf


# ---------------------------------------------------------------- all steps

def grow(D, M, f, S, name="new", slide=True, rounds=2, iters=700, log=print):
    """One new joint for the patch S (track point indices) of the fit f of model M.
    -> (new model, its fit, info), or None if the patch does not move like one rigid part."""
    K = len(M.parents)
    par = parent_of(M.parents, patch_weight(D, M.W, S))
    c = D.X[S].mean(0).numpy()
    in_part = own_part(D, S)
    cur, best = M, f
    for k in range(rounds):
        Rp, tp = forward_kinematics(cur.rig(), best["r6d"], best["t"])
        Rp, tp = Rp[:, par], tp[:, par]
        if k == 0:
            old = f["pred"]
        else:  # where the points would be without the new joint, in the refitted pose
            still = pose_all(D, M, dict(r6d=best["r6d"][:, :-1], t=best["t"][:, :-1]))
            old = project_tracks(D, torch.from_numpy(still))[0].numpy()
        R, s, err = rigid_motion(D, S, Rp, tp, c)
        p, axis = hinge(D, R, s, c)
        how, left = "", None
        if slide and k == rounds - 1:
            p, how, left = place(D, R, s, c, p, axis, in_part)

        X = torch.from_numpy(((D.X.numpy() - p) @ R.transpose(0, 2, 1) + p).astype(np.float32))
        new = D.cam.project(X @ Rp.transpose(1, 2) + tp[:, None])[0].numpy()
        m, mt, conf = skin_share(D, old, new)
        if (m > 0.5).sum() < min(50, 0.01 * len(D.V)) or not np.isfinite(R).all():
            log(f"  round {k}: no usable joint (skin on {int((m > 0.5).sum())} vertices)", flush=True)
            return None
        cur = M.add(name, par, p.astype(np.float32), m)
        turn = torch.from_numpy(R[:, :2].reshape(D.T, 1, 6)).float()
        init = dict(r6d=torch.cat([best["r6d"][:, :K], turn], 1), t=torch.cat([best["t"][:, :K], torch.zeros(D.T, 1, 3)], 1))
        best = fit(D, cur, iters, init=init)
        clean = np.where((mt > 0.8) & (conf > 0.3))[0]
        S = clean if len(clean) >= 8 else S  # too few clean points: keep the patch it came from
        angle = np.degrees([np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)) for r in R])
        log(f"  round {k}: parent {M.names[par]}, one rigid motion fits the patch to {err:.2f} px, turn up to {angle.max():.1f} deg, "
            f"joint {p.round(3).tolist()} axis {axis.round(3).tolist()} {how} {left or ''}, skin on {int((m > 0.5).sum())} vertices, "
            f"mean residual {np.nanmean(best['res']):.2f} px", flush=True)
    return cur, best, dict(parent=M.names[par], pivot=p, axis=axis, angle=angle, m=m, S=S, how=how, unexplained=left)

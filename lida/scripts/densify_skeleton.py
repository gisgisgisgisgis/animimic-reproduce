"""Make UniRig's skeleton denser before UniRig's skinning step.

The advisor's 2026-11-26 idea: start from a very dense rig and merge joints during optimization. UniRig has no
joint-count setting (its transformer decides), but its skin model accepts any skeleton, so we add joints ourselves
and let UniRig predict weights for the result.

Works on UniRig's extracted skeleton npz (<seq>/skeleton/raw_data.npz, written by `src.data.extract` on
skeleton.fbx), in UniRig's own frame. Two modes:

  split    every bone becomes --cuts + 1 equal pieces. Short bones (toes, ears) get as many joints as the spine,
           so regions that were already dense get denser, and the trunk stays empty.
  uniform  aims at one joint spacing everywhere, --spacing (a fraction of the model's longest side):
           1. each bone is cut into round(length / spacing) pieces (short bones stay whole);
           2. farthest-point sampling over points inside the body (tet centroids from <seq>/tet.npz) adds a joint
              wherever the body is farther than --spacing from every joint (humps, belly, chest);
           3. each added joint becomes a child of the bone that already drives that part of the body: the joint
              with the largest weight in UniRig's original skinning around the point (8 nearest surface vertices
              of rigged.glb), at the piece of that bone nearest the point. Attaching to the nearest joint instead
              would hang belly joints from the legs, so the belly would swing with a leg.

uniform mode takes --metric for steps 2 and 3 (animamimic/rigops/distance.py):
  euclid    straight-line distance (as above).
  geodesic  distance along the surface: a joint is added wherever the surface is farther than --spacing from every
            joint along the surface, at the deepest inside point under that spot.
  inbody    distance through the inside of the body (tet dual graph): a joint is added wherever the inside is
            farther than --spacing from every joint along paths that stay inside.
--attach decides the bone a new joint hangs from:
  skin         the bone with the largest UniRig weight on the 8 surface vertices nearest in a straight line (step 3);
               between two legs that touch, the vote can go to the other leg.
  skin_metric  the same vote over the 8 surface vertices nearest by --metric, so only the body part the point is
               inside of votes (default for geodesic and inbody).
  metric       the nearest piece of any original bone by --metric. Hangs belly joints from the top of a leg.

In both modes every original joint keeps its position. A child whose head sits on its parent's tail (a connected
chain) hangs from the last piece of the parent; a child that starts elsewhere (branch joints such as the root,
whose tail points away from its children) stays on the parent joint itself. Parents always come before children.

  python scripts/densify_skeleton.py --mode split --cuts 1 \
      --src data/real_camel/skeleton/raw_data.npz --dst data/real_camel_dense/skeleton/raw_data.npz
  python scripts/densify_skeleton.py --mode uniform --spacing 0.08 --rig_glb data/real_camel/rigged.glb \
      --tet data/real_camel/tet.npz --src data/real_camel/skeleton/raw_data.npz \
      --dst data/real_camel_uniform/skeleton/raw_data.npz
(uniform mode reads the glb and needs the project's .venv; split mode needs only numpy)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def split_bones(J0, T0, P0, names0, M0, pieces, connect_tol):
    joints, tails, parents, names, mats, src_col = [], [], [], [], [], []
    first, last = {}, {}  # original joint -> index of the first / last piece of its bone
    for j in range(len(J0)):
        head, tail, k = J0[j], T0[j], pieces[j]
        pts = [head + (tail - head) * i / k for i in range(k + 1)]
        first[j] = len(joints)
        for i in range(k):
            idx = len(joints)
            joints.append(pts[i])
            tails.append(pts[i + 1])
            if i == 0:
                p = P0[j]
                if p is None:
                    parents.append(None)
                else:  # connected to the parent's tail -> hang from its last piece, else from the parent joint
                    on_tail = np.linalg.norm(J0[j] - T0[p]) < connect_tol
                    parents.append(last[p] if on_tail else first[p])
                names.append(names0[j])
                src_col.append(j)
            else:
                parents.append(idx - 1)
                names.append(f"{names0[j]}_s{i}")
                src_col.append(-1)
            m = M0[j].copy()
            m[:3, 3] = pts[i]
            mats.append(m)
        last[j] = len(joints) - 1
    return joints, tails, parents, names, mats, src_col, first, last


def load_source_rig(rig_glb, raw):
    """The seq's rigged.glb in UniRig's npz frame: affine map (fitted on the shared joints, exact up to fp), its
    scale, the surface vertices mapped into the npz frame, and each vertex's skin as (npz joint index, weight)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from animamimic.gltf_rig import RiggedGLB
    g = RiggedGLB(rig_glb)
    rig = g.rig()
    names = [g.g.nodes[n].name for n in g.joint_nodes]
    raw_names = [str(n) for n in raw["names"]]
    to_raw = np.asarray([raw_names.index(n) for n in names])
    A = rig.joints.cpu().numpy().astype(np.float64)
    B = raw["joints"][to_raw].astype(np.float64)
    X = np.c_[A, np.ones(len(A))]
    M = np.linalg.lstsq(X, B, rcond=None)[0]
    err = float(np.abs(X @ M - B).max())
    if err > 1e-3:
        raise SystemExit(f"{rig_glb} and the npz do not share a frame (residual {err:.4f})")
    V = g.mesh().verts.cpu().numpy().astype(np.float64)
    verts = np.c_[V, np.ones(len(V))] @ M
    skin_idx = to_raw[rig.skin_idx.cpu().numpy()]
    skin_w = rig.skin_w.cpu().numpy()
    return M, float(np.cbrt(abs(np.linalg.det(M[:3])))), verts, skin_idx, skin_w


def farthest_points(heads, pts, s):
    """Farthest-point sampling until every inside point is within s of a joint."""
    from scipy.spatial import cKDTree
    dist = cKDTree(heads).query(pts)[0]
    new = []
    while dist.max() > s:
        i = int(dist.argmax())
        new.append(pts[i])
        dist = np.minimum(dist, np.linalg.norm(pts - pts[i], axis=1))
    return new


def farthest_points_graph(graph, heads, s, samples, place):
    """Farthest-point sampling by graph distance: until every sample node is within s of a joint along the graph.
    samples: node indices that must be covered; place(node) -> the 3D point for a joint added at that node."""
    dist = graph.from_nodes(graph.place(heads))
    sd = dist[samples]
    reach = np.isfinite(sd)
    if not reach.all():
        print(f"[warn] {int((~reach).sum())} sample points are not connected to any joint; left out")
    samples, sd = samples[reach], sd[reach]
    new = []
    while sd.size and sd.max() > s:
        i = int(samples[sd.argmax()])
        new.append(place(i))
        sd = np.minimum(sd, graph.from_nodes([i], limit=sd.max())[samples])
    return new, float(sd.max()) if sd.size else 0.0


def nearest_piece_graph(graph, p, joints, tails, n_pieces, k=5):
    """Index of the piece (among the first n_pieces) nearest p along the graph; pieces are sampled at k points."""
    d = graph.from_nodes(graph.place([p]))
    u = np.linspace(0.0, 1.0, k)
    best, best_d = 0, np.inf
    for i in range(n_pieces):
        pts = joints[i][None] + u[:, None] * (tails[i] - joints[i])[None]
        dd = float(d[graph.place(pts)].min())
        if dd < best_d:
            best, best_d = i, dd
    return best


def driving_bone_graph(p, graph, vert_nodes, verts, skin_idx, skin_w, n_bones, k=8):
    """driving_bone, with the k surface vertices nearest p by graph distance (straight distance breaks ties)."""
    d = graph.from_nodes(graph.place([p]))[vert_nodes] + 1e-3 * np.linalg.norm(verts[:, :3] - p, axis=1)
    nn = np.argsort(d)[:k]
    w = np.zeros(n_bones)
    np.add.at(w, skin_idx[nn].ravel(), skin_w[nn].ravel())
    return int(w.argmax())


def driving_bone(p, verts_tree, skin_idx, skin_w, n_bones, k=8):
    """The original joint with the largest skin weight on the k surface vertices nearest p."""
    _, nn = verts_tree.query(p, k=k)
    w = np.zeros(n_bones)
    np.add.at(w, skin_idx[nn].ravel(), skin_w[nn].ravel())
    return int(w.argmax())


def nearest_piece(p, joints, tails, first, last, j0):
    """Index of the piece of original bone j0 whose segment passes closest to p."""
    best, best_d = first[j0], np.inf
    for i in range(first[j0], last[j0] + 1):
        a, b = joints[i], tails[i]
        ab = b - a
        u = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
        dd = np.linalg.norm(p - (a + u * ab))
        if dd < best_d:
            best, best_d = i, dd
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--mode", choices=["split", "uniform"], default="split")
    ap.add_argument("--cuts", type=int, default=1, help="split mode: new joints per bone (1 = each bone in two)")
    ap.add_argument("--spacing", type=float, default=0.08, help="uniform mode: joint spacing, fraction of the "
                    "model's longest side (UniRig's median bone on the camel is 0.079)")
    ap.add_argument("--rig_glb", help="uniform mode: the seq's rigged.glb (to map tet points into UniRig's frame)")
    ap.add_argument("--tet", help="uniform mode: the seq's tet.npz (points inside the body)")
    ap.add_argument("--metric", choices=["euclid", "geodesic", "inbody"], default="euclid",
                    help="uniform mode: distance for filling the body and attaching new joints")
    ap.add_argument("--attach", choices=["skin", "skin_metric", "metric"], default=None,
                    help="uniform mode: how a new joint picks its parent bone (default: skin for euclid, skin_metric "
                    "otherwise; see above)")
    ap.add_argument("--connect_tol", type=float, default=1e-4,
                    help="a child whose head is this close to its parent's tail is a connected chain")
    args = ap.parse_args()

    d = dict(np.load(args.src, allow_pickle=True))
    J0 = d["joints"].astype(np.float64)
    T0 = d["tails"].astype(np.float64)
    P0 = d["parents"]
    names0 = [str(n) for n in d["names"]]
    M0 = d["matrix_local"]
    skin0 = d["skin"]
    n0 = len(J0)
    assert all(P0[j] is None or P0[j] < j for j in range(n0)), "expected parents before children"
    L0 = np.linalg.norm(T0 - J0, axis=1)
    info = {"mode": args.mode, "joints_before": n0}

    if args.mode == "split":
        pieces = [args.cuts + 1] * n0
    else:
        if not (args.rig_glb and args.tet):
            raise SystemExit("uniform mode needs --rig_glb and --tet")
        # UniRig's frame is the glb frame scaled by `scale`
        M, scale, verts, skin_idx, skin_w = load_source_rig(args.rig_glb, d)
        s = args.spacing * scale
        pieces = [max(1, int(round(length / s))) for length in L0]
        tet = np.load(args.tet)
        inside = tet["verts"][tet["tets"]].mean(1)  # tet centroids are strictly inside the body
        pts = np.c_[inside, np.ones(len(inside))] @ M
    # Keep every cut joint inside the mesh's bounding box. UniRig centres mesh and joints together before skinning but
    # undoes it with the mesh's box alone (augment.py, merge.py), so a joint outside the mesh (a hoof bone's tail can
    # reach below the foot) shifts the whole skeleton in rigged.glb.
    lo, hi = d["vertices"].min(0) - 1e-6, d["vertices"].max(0) + 1e-6
    info["bones_cut_less"] = []
    for j in range(n0):
        k = pieces[j]
        while k > 1 and any(((q < lo) | (q > hi)).any() for q in (J0[j] + (T0[j] - J0[j]) * i / k for i in range(1, k))):
            k -= 1
        if k < pieces[j]:
            info["bones_cut_less"].append([names0[j], pieces[j], k])
            pieces[j] = k
    joints, tails, parents, names, mats, src_col, first, last = split_bones(J0, T0, P0, names0, M0, pieces,
                                                                           args.connect_tol)
    info["after_split"] = len(joints)

    if args.mode == "uniform":
        from scipy.spatial import cKDTree
        info["gap_before"] = round(float(cKDTree(J0).query(pts)[0].max() / scale), 4)
        attach = args.attach or ("skin" if args.metric == "euclid" else "skin_metric")
        if attach == "skin_metric" and args.metric == "euclid":
            attach = "skin"
        info["metric"], info["attach"] = args.metric, attach
        graph = None
        if args.metric == "euclid":
            new = farthest_points(np.asarray(joints), pts, s)
        else:
            from animamimic.rigops.distance import inbody_graph, surface_graph
            if args.metric == "inbody":
                graph = inbody_graph(np.c_[tet["verts"], np.ones(len(tet["verts"]))] @ M, tet["tets"])
                samples = np.arange(len(graph.pos))
                new, gap = farthest_points_graph(graph, np.asarray(joints), s, samples, lambda i: graph.pos[i].copy())
            else:
                graph = surface_graph(d["vertices"], d["faces"])
                node = graph.place(pts)
                depth = cKDTree(graph.pos).query(pts)[0]  # distance of each inside point to the surface
                deepest = {}
                for i in np.argsort(depth):  # the deepest inside point under each surface node wins
                    deepest[int(node[i])] = pts[i]
                samples = np.asarray(sorted(deepest))
                new, gap = farthest_points_graph(graph, np.asarray(joints), s, samples, lambda i: deepest[int(i)].copy())
            info["gap_after_metric"] = round(gap / scale, 4)
        n_orig = len(joints)
        if attach == "skin":
            vtree = cKDTree(verts)
            par = [nearest_piece(p, joints, tails, first, last, driving_bone(p, vtree, skin_idx, skin_w, n0))
                   for p in new]
        elif attach == "skin_metric":
            vert_nodes = graph.place(verts[:, :3])
            par = [nearest_piece(p, joints, tails, first, last,
                                 driving_bone_graph(p, graph, vert_nodes, verts, skin_idx, skin_w, n0)) for p in new]
        elif graph is None:  # euclid metric, attach to the nearest original piece in a straight line
            par = [nearest_piece(p, joints, tails, {0: 0}, {0: n_orig - 1}, 0) for p in new]
        else:
            par = [nearest_piece_graph(graph, p, joints, tails, n_orig) for p in new]
        for i, (p, k) in enumerate(zip(new, par)):
            direction = p - joints[k]
            direction = direction / max(np.linalg.norm(direction), 1e-9)
            joints.append(p)
            tails.append(p + direction * s / 2)
            parents.append(k)
            names.append(f"fill_{i}")
            m = mats[k].copy()
            m[:3, 3] = p
            mats.append(m)
            src_col.append(-1)
        info["added_inside"] = len(new)
        info["gap_after"] = round(float(cKDTree(np.asarray(joints)).query(pts)[0].max() / scale), 4)
        info["spacing"] = args.spacing

    n = len(joints)
    # UniRig predicts the weights; the extracted skin only needs a matching shape. Keep the original columns.
    skin = np.zeros((skin0.shape[0], n), dtype=skin0.dtype)
    for new_col, old in enumerate(src_col):
        if old >= 0:
            skin[:, new_col] = skin0[:, old]
    parents_arr = np.empty(n, dtype=object)
    parents_arr[:] = parents
    assert all(p is None or p < i for i, p in enumerate(parents)), "parents must come before children"
    d.update(joints=np.asarray(joints, np.float32), tails=np.asarray(tails, np.float32), parents=parents_arr,
             names=np.asarray(names), matrix_local=np.asarray(mats, np.float32), skin=skin)
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.dst, **d)
    info["joints_after"] = n
    json.dump(info, open(Path(args.dst).with_name("densify.json"), "w"), indent=1)
    print(f"{n0} -> {n} joints; {info}; wrote {args.dst}")


if __name__ == "__main__":
    main()

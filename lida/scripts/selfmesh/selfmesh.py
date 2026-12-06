"""Self-built articulated quadruped mesh: an SDF body (procedural_animals' anatomy recipe, pa/) plus a head that can
open its mouth and close its eyes, meshed with surface nets, with its own skeleton and skin weights.

What the head adds to the anatomy recipe (species_self.ART, head frame):
  mouth  a thin slit along the lip line (upper and lower lips are separate surfaces even at rest), an oral cavity
         behind it and a tongue on the cavity floor; everything below the lip line belongs to the jaw bone, so
         turning the jaw opens the mouth and shows the cavity and the tongue.
  eyes   each eyeball is its own closed surface sitting in a socket; the lids are a shell around the socket with an
         almond-shaped fissure; lid bones (lidU/lidD) turn about the fissure's horizontal axis through the eye
         centre, so the rim slides over the eyeball and closes the eye.
  ears and tail have their own bones; skin weights come from which body part (primitive) a vertex belongs to.

Vertex tags (for colouring): 0 skin, 1 mouth inside, 2 tongue, 3 eyeball (white), 4 iris, 5 pupil, 6 lid inside,
7 nose pad, 8 inner side of the lips.
Model space: X forward, Y left, Z up, metres.

  python scripts/selfmesh/selfmesh.py --species puppy --voxel 0.0022 --out outputs/selfmesh/puppy_rest.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pa import anatomy, sdf  # noqa: E402
from species_self import ART, SPECIES  # noqa: E402

TAGS = dict(skin=0, mouth=1, tongue=2, eyeball=3, iris=4, pupil=5, lid_inside=6, nose=7, lip=8)
SIDES = ("L", "R")


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def smax(a, b, k):
    return -sdf.smin(-a, -b, k)


def head_frame(J):
    return J["occiput"], anatomy.basis(J["nose"] - J["occiput"])  # columns: towards the nose, left, up


class Model:
    """Primitives of one animal for given joints J (pa.anatomy.build_joints(spec) for the rest pose)."""

    def __init__(self, spec, art, J=None):
        self.spec, self.art = spec, art
        self.J = dict(anatomy.build_joints(spec) if J is None else J)
        J = self.J
        for k, v in spec.get("extra_joints", {}).items():  # e.g. a cow's bell
            J.setdefault(k, np.array(v, float))
        self.bones = anatomy.bone_table(spec) + list(spec.get("extra_bones", []))
        self.body = [p for p in anatomy.build_prims(spec, J)]
        self.carve, self.post, self.eyes = [], [], []
        o, H = head_frame(J)
        self.head_o, self.H = o, H
        at = lambda x, y, z: o + H @ np.array([x, y, z], float)
        m = art["mouth"]
        c, s = np.cos(np.radians(m["tilt_deg"])), np.sin(np.radians(m["tilt_deg"]))
        Rm = H @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])  # slit tilted about the lateral axis (front higher)
        self.mouth_R = Rm
        mid = 0.5 * (m["corner"] + m["front"])
        self.mouth_c = at(mid, 0, m["z"])
        self.carve.append(sdf.ellipsoid(self.mouth_c, [0.5 * (m["front"] - m["corner"]), m["half_width"], m["half_gap"]],
                                        "head", "head", m["k"], Rm, tag="slit"))
        cv = m["cavity"]
        self.carve.append(sdf.ellipsoid(at(cv["x"], 0, cv["z"]), cv["r"], "head", "head", m["k"], H, tag="cavity"))
        tg = m["tongue"]
        self.post.append(sdf.ellipsoid(at(tg["x"], 0, tg["z"]), tg["r"], "jaw", "head", m["k"], H, tag="tongue"))
        e = art["eye"]
        r_s = e["r_eye"] + e["gap"]
        self.eye_frames = {}
        for sd, sg in zip(SIDES, (1.0, -1.0)):
            E = J["eye" + sd]
            n = unit(H @ np.array([e["out"][0], sg * e["out"][1], e["out"][2]]))
            t = unit(np.cross(H[:, 2], n))  # horizontal tangent of the fissure (points forward on the L side)
            v = np.cross(n, t)
            if v @ H[:, 2] < 0:
                t, v = -t, -v
            self.eye_frames[sd] = (E, n, t, v)
            self.body.append(sdf.ellipsoid(E, [r_s + e["lid"]] * 3, "head", "head", e["k"], None, tag="eyeshell"))
            self.carve.append(sdf.ellipsoid(E, [r_s] * 3, "head", "head", e["kc"], None, tag="socket"))
            Rf = np.stack([n, t, v], 1)
            self.carve.append(sdf.ellipsoid(E + n * (r_s + 0.5 * e["lid"]), [0.5 * e["lid"] + 0.003, e["fissure"][0],
                                            e["fissure"][1]], "head", "head", e["kc"], Rf, tag="fissure"))
            self.eyes.append(sdf.ellipsoid(E, [e["r_eye"]] * 3, "head", "head", 0.0, None, tag="eyeball" + sd))
            J["eyeT" + sd] = E + 0.012 * t
        for sd in SIDES:
            self.bones.append(("lidU" + sd, "eye" + sd, "eyeT" + sd, "head"))
            self.bones.append(("lidD" + sd, "eye" + sd, "eyeT" + sd, "head"))
        self.kc = 0.5 * (m["kc"] + e["kc"])
        if "seat" in e:
            seat_eyes(self)

    # ---- field ---------------------------------------------------------------------------------------------------
    def field(self, p):
        F = sdf.eval_points(self.body, p)
        C = sdf.eval_points(self.carve, p)
        F = smax(F, -C, self.kc)
        return sdf.smin(F, sdf.eval_points(self.post, p), self.art["mouth"]["k"])

    def grid(self, voxel):
        lo, n = sdf.make_grid(self.body, voxel)
        F = sdf.eval_grid(self.body, lo, n, voxel)
        for prims, op in ((self.carve, "carve"), (self.post, "post")):
            a = np.min([p.aabb()[0] for p in prims], 0) - 0.01
            b = np.max([p.aabb()[1] for p in prims], 0) + 0.01
            i0 = np.maximum(np.floor((a - lo) / voxel).astype(int), 0)
            i1 = np.minimum(np.ceil((b - lo) / voxel).astype(int) + 1, n)
            ax = [lo[k] + voxel * np.arange(i0[k], i1[k]) for k in range(3)]
            X, Y, Z = np.meshgrid(*ax, indexing="ij")
            P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
            sl = tuple(slice(i0[k], i1[k]) for k in range(3))
            d = sdf.eval_points(prims, P).reshape(X.shape)
            F[sl] = smax(F[sl], -d, self.kc) if op == "carve" else sdf.smin(F[sl], d, self.art["mouth"]["k"])
        return F, lo

    def project(self, v, iters=4, h=1e-5, cap=0.002):
        for _ in range(iters):
            d = self.field(v)
            g = np.stack([(self.field(v + h * e) - self.field(v - h * e)) / (2 * h) for e in np.eye(3)], 1)
            step = (d / np.maximum((g * g).sum(1), 1e-6))[:, None] * g
            nrm = np.linalg.norm(step, axis=1, keepdims=True)
            v = v - step * np.minimum(1.0, cap / np.maximum(nrm, 1e-12))
        return v

    # ---- mesh ----------------------------------------------------------------------------------------------------
    def mesh(self, voxel, faces_target=70000, min_component=300):
        """Surface nets on a fine grid (the lip slit and the lids need ~3 voxels), decimated to `faces_target`
        faces with fast_simplification, then snapped back onto the field."""
        import fast_simplification
        F, lo = self.grid(voxel)
        verts, quads = sdf.surface_nets(F, lo, voxel)
        del F
        verts = sdf.relax(verts, quads, 1)
        faces = sdf.triangles(quads, verts)
        verts, faces = keep_components(verts, faces, min_component)
        n0 = len(faces)
        if n0 > faces_target:
            verts, faces = fast_simplification.simplify(verts.astype(np.float32), faces.astype(np.int32),
                                                        target_reduction=1 - faces_target / n0)
            verts, faces = verts.astype(np.float64), faces.astype(np.int64)
        verts = self.project(verts)
        print(f"surface nets {n0} faces at voxel {voxel} -> {len(faces)} faces")
        tags = np.zeros(len(verts), np.int64)
        # eyeballs: separate closed surfaces
        e = self.art["eye"]
        for eb in self.eyes:
            ev, ef = sphere_mesh(eb.c, eb.r[0], eb.r[0] / e.get("sphere_res", 6))
            sd = eb.tag[-1]
            E, n, t, v = self.eye_frames[sd]
            cosang = ((ev - eb.c) / eb.r[0]) @ n
            et = np.where(cosang > np.cos(np.radians(e.get("pupil_deg", 17))), TAGS["pupil"],
                          np.where(cosang > np.cos(np.radians(e.get("iris_deg", 38))), TAGS["iris"], TAGS["eyeball"]))
            faces = np.concatenate([faces, ef + len(verts)])
            verts = np.concatenate([verts, ev])
            tags = np.concatenate([tags, et])
        body = tags == 0
        P = verts[body]
        Cm = sdf.eval_points([p for p in self.carve if p.tag in ("slit", "cavity")], P)
        Cc = sdf.eval_points([p for p in self.carve if p.tag == "cavity"], P)
        Ce = sdf.eval_points([p for p in self.carve if p.tag in ("socket", "fissure")], P)
        Dt = sdf.eval_points(self.post, P)
        Dn = sdf.eval_points([p for p in self.body if p.tag == "nosepad"], P)
        tb = np.zeros(len(P), np.int64)
        tb[Dn < 0.0015] = TAGS["nose"]
        tb[Ce < self.art["eye"].get("rim", 0.8) * voxel] = TAGS["lid_inside"]  # lid margin (dark rim)
        tb[Cm < 0.8 * voxel] = TAGS["lip"]  # inner side of the lips: dark, like a dog's lip margin
        lip_depth = self.art["mouth"].get("lip_depth")
        if lip_depth:  # red only deeper than lip_depth below the uncarved surface: a shut mouth shows a dark line
            depth = -sdf.eval_points(self.body, P)
            tb[(Cm < 0.8 * voxel) & (depth >= lip_depth)] = TAGS["mouth"]
        else:
            tb[(Cm < 0.8 * voxel) & (Cc < 0.004)] = TAGS["mouth"]  # the cavity behind them: red
        tb[np.abs(Dt) < 0.8 * voxel] = TAGS["tongue"]
        tags[body] = tb
        return verts, faces, tags

    def joints_and_bones(self):
        names = [b[0] for b in self.bones]
        heads = np.array([self.J[b[1]] for b in self.bones])
        tails = np.array([self.J[b[2]] for b in self.bones])
        parents = np.array([names.index(b[3]) if b[3] else -1 for b in self.bones])
        return names, heads, tails, parents


EYE_TAGS = ("eyeshell", "socket", "fissure")


def seat_eyes(model):
    """Move each eye (eyeball, socket, lid shell, fissure, eye joints) along its outward direction until the face
    without the eye parts has its surface at r_socket + seat * lid from the eye centre. Without this an eye placed
    by the anatomy recipe can stand out of the face, and its lid shell shows as a ring around the eyeball."""
    e = model.art["eye"]
    r_s = e["r_eye"] + e["gap"]
    face = [p for p in model.body if p.tag not in EYE_TAGS]
    ts = np.linspace(-0.6 * r_s, 4.0 * r_s, 1200)
    for sd in SIDES:
        E, n, t, v = model.eye_frames[sd]
        d = sdf.eval_points(face, E + ts[:, None] * n)
        out = np.nonzero((d[:-1] <= 0) & (d[1:] > 0))[0]
        if not len(out):
            continue
        i = out[-1]
        t_surf = ts[i] + (ts[i + 1] - ts[i]) * (-d[i]) / (d[i + 1] - d[i])
        shift = (t_surf - (r_s + e["seat"] * e["lid"])) * n
        for p in model.body + model.carve + model.eyes:
            if (p.tag in EYE_TAGS and np.linalg.norm(p.c - E) < 2 * r_s) or p.tag == "eyeball" + sd:
                p.c = p.c + shift
        for name in ("eye" + sd, "eyeT" + sd):
            model.J[name] = model.J[name] + shift
        model.eye_frames[sd] = (E + shift, n, t, v)


def keep_components(verts, faces, min_size):
    """Drop small disconnected bits that the carving can leave behind."""
    parent = np.arange(len(verts))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(len(verts))])
    _, inv, cnt = np.unique(roots, return_inverse=True, return_counts=True)
    keep_v = cnt[inv] >= min_size
    remap = -np.ones(len(verts), np.int64)
    remap[keep_v] = np.arange(keep_v.sum())
    f = remap[faces]
    return verts[keep_v], f[(f >= 0).all(1)]


def sphere_mesh(c, r, voxel):
    pr = sdf.ellipsoid(c, [r] * 3, "head", "head", 0.0)
    lo, n = sdf.make_grid([pr], voxel, pad=2 * voxel)
    F = sdf.eval_grid([pr], lo, n, voxel)
    v, q = sdf.surface_nets(F, lo, voxel)
    v = c + r * (v - c) / np.maximum(np.linalg.norm(v - c, axis=1, keepdims=True), 1e-12)
    return v, sdf.triangles(q, v)


# ---- skin weights ------------------------------------------------------------------------------------------------
def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def skin_weights(model, verts, faces, tags, sigma=0.004, tau=0.012, smooth_iters=4):
    """procedural_animals' ownership skinning (weights follow the primitives each bone owns, shared with the
    neighbouring bones along the bone segments, edge-smoothed), then the head rules: below the lip line -> jaw,
    above -> head; around each eye the lid shell -> lidU (above the fissure) / lidD (below), fading out over the
    brow and cheek; eyeballs -> head. Returns (names, W) with W dense (V, B)."""
    names, heads, tails, parents = model.joints_and_bones()
    B = len(names)
    col = {n: j for j, n in enumerate(names)}
    prims = model.body + model.post
    owned = {n: [p for p in prims if p.bone == n] for n in names}
    D = np.full((len(verts), B), 1e3)
    sig = np.full(B, sigma)
    for j, n in enumerate(names):
        for p in owned[n]:
            D[:, j] = np.minimum(D[:, j], p.eval(verts))
        if owned[n]:
            sig[j] = max(sigma, 0.35 * max(p.k for p in owned[n]))
    Wown = np.exp(-np.maximum(D - D.min(1, keepdims=True), 0) / sig[None, :])
    Wown[:, [col[n] for n in names if not owned[n]]] = 0
    Wown /= Wown.sum(1, keepdims=True)
    nbr = {n: {n} for n in names}
    for n, h, t, par in model.bones:
        if par:
            nbr[n].add(par)
            nbr[par].add(n)
    S = np.stack([_seg_dist(verts, heads[j], tails[j]) for j in range(B)], 1)
    W = np.zeros_like(Wown)
    for j, n in enumerate(names):
        idx = [col[m] for m in sorted(nbr[n]) if not m.startswith("lid")]
        Sl = S[:, idx]
        share = np.exp(-(Sl - Sl.min(1, keepdims=True)) / tau)
        share /= share.sum(1, keepdims=True)
        W[:, idx] += Wown[:, j:j + 1] * share
    W = smooth_weights(W, faces, smooth_iters)

    # mouth: in front of the mouth corner, the lip line decides head vs jaw
    art = model.art
    m = art["mouth"]
    q = (verts - model.mouth_c) @ model.mouth_R  # along, lateral, up in the slit's frame
    o, H = model.head_o, model.H
    loc = (verts - o) @ H
    in_muzzle = (loc[:, 0] > m["corner"] - 0.012) & (np.abs(loc[:, 1]) < m["half_width"] + 0.012) & \
                (np.abs(q[:, 2]) < 0.045) & (S[:, col["head"]] < 0.06)
    up = smoothstep(0.5 + q[:, 2] / (1.2 * m["half_gap"]))  # 0 below the slit, 1 above (sharp: lips are apart)
    behind = smoothstep((loc[:, 0] - (m["corner"] - 0.012)) / 0.012)  # fade in from behind the corner
    hj = W[:, col["head"]] + W[:, col["jaw"]]
    target_head, target_jaw = hj * up, hj * (1 - up)
    blend = np.where(in_muzzle, behind, 0.0)
    W[:, col["head"]] = (1 - blend) * W[:, col["head"]] + blend * target_head
    W[:, col["jaw"]] = (1 - blend) * W[:, col["jaw"]] + blend * target_jaw
    # above the lip line, extended back to the jaw hinge, nothing follows the jaw (no creases at the eyes and brow)
    hinge_x = (model.J["jawHinge"] - o) @ H[:, 0]
    above = (q[:, 2] > 1.5 * m["half_gap"]) & (loc[:, 0] > hinge_x - 0.012) & (S[:, col["head"]] < 0.07)
    lift = smoothstep((q[:, 2] - 1.5 * m["half_gap"]) / 0.004) * above
    W[:, col["head"]] += W[:, col["jaw"]] * lift
    W[:, col["jaw"]] *= 1 - lift
    W[tags == TAGS["tongue"], :] = 0
    W[tags == TAGS["tongue"], col["jaw"]] = 1

    # eyelids
    e = art["eye"]
    r_s = e["r_eye"] + e["gap"]
    band = e.get("band", 0.007)
    for sd in SIDES:
        E, n, t, v = model.eye_frames[sd]
        rel = verts - E
        d = np.linalg.norm(rel, axis=1)
        qq = rel / np.maximum(d, 1e-9)[:, None]
        radial = np.clip(1 - (d - r_s - e["lid"]) / band, 0, 1) * (d < r_s + e["lid"] + band)
        front = smoothstep((qq @ n + 0.1) / 0.35)
        vert = qq @ v
        wu = radial * front * smoothstep(vert / 0.18)
        wd = radial * front * smoothstep(-vert / 0.18) * 0.8
        lid_w = np.clip(wu + wd, 0, 1)
        sel = (lid_w > 0) & (tags != TAGS["eyeball"]) & (tags != TAGS["iris"]) & (tags != TAGS["pupil"])
        W[sel] *= (1 - lid_w[sel])[:, None]
        W[sel, col["lidU" + sd]] += wu[sel]
        W[sel, col["lidD" + sd]] += wd[sel]
    eyes = np.isin(tags, [TAGS["eyeball"], TAGS["iris"], TAGS["pupil"]])
    W[eyes] = 0
    W[eyes, col["head"]] = 1
    W = np.maximum(W, 0)
    W /= W.sum(1, keepdims=True)
    # at most 4 bones per vertex
    np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1)
    W[W < 0.01] = 0
    W /= W.sum(1, keepdims=True)
    return names, W


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def smooth_weights(W, faces, iters):
    a = faces.ravel()
    b = np.roll(faces, -1, axis=1).ravel()
    i = np.concatenate([a, b])
    k = np.concatenate([b, a])
    deg = np.bincount(i, minlength=len(W)).astype(float)[:, None]
    for _ in range(iters):
        acc = np.zeros_like(W)
        np.add.at(acc, i, W[k])
        W = 0.5 * W + 0.5 * acc / np.maximum(deg, 1)
    return W


def build(species, voxel, J=None, faces=70000):
    spec, art = SPECIES[species], ART[species]
    model = Model(spec, art, J)
    verts, faces, tags = model.mesh(voxel, faces)
    names, W = skin_weights(model, verts, faces, tags)
    names_b, heads, tails, parents = model.joints_and_bones()
    assert names == names_b
    return model, dict(verts=verts, faces=faces, tags=tags, W=W.astype(np.float32), bone_names=np.array(names),
                       bone_heads=heads, bone_tails=tails, bone_parents=parents)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="puppy")
    ap.add_argument("--voxel", type=float, default=0.0011)
    ap.add_argument("--faces", type=int, default=70000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, d = build(a.species, a.voxel, faces=a.faces)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **d)
    t = d["tags"]
    print(f"{len(d['verts'])} vertices, {len(d['faces'])} faces, {len(d['bone_names'])} bones; tags",
          {k: int((t == v).sum()) for k, v in TAGS.items()})


if __name__ == "__main__":
    main()

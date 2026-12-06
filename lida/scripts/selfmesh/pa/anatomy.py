"""
Parametric quadruped: one skeleton topology + one primitive recipe, driven by
per-species joint tables and shape dimensions (see species.py).

Axes: X forward, Y left, Z up, ground at z = 0.  Left-side joints/prims are
authored with y > 0 and mirrored to the right.
"""
import numpy as np

from . import sdf

Z = np.array([0.0, 0.0, 1.0])
SIDES = ("L", "R")


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def basis(xdir, up=Z):
    """Rotation whose columns are (along, lateral, up-ish)."""
    x = unit(xdir)
    y = np.cross(up, x)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross([1.0, 0, 0], x)
    y = unit(y)
    z = np.cross(x, y)
    return np.stack([x, y, z], 1)


def lerp(a, b, t):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * t


def mirror(p):
    p = np.array(p, float)
    p[1] = -p[1]
    return p


# ---------------------------------------------------------------------------
# skeleton
# ---------------------------------------------------------------------------
AXIAL = ["nose", "occiput", "neckMid", "neckBase", "chestMid", "thoraxRear",
         "lumbarMid", "lumbosacral", "tailBase", "jawHinge", "jawTip"]
LIMB_JOINTS = ["scapTop", "shoulder", "elbow", "wrist", "mcp", "ftoe",
               "hip", "knee", "hock", "mtp", "htoe", "earBase", "earTip", "eye"]


AXIAL_BONES = ("pelvis", "spine1", "spine2", "spine3", "chest", "neck1", "neck2", "head", "jaw")


def build_joints(spec):
    J = {k: np.array(v, float) for k, v in spec["joints"].items() if k in AXIAL}
    for k in LIMB_JOINTS:
        v = np.array(spec["joints"][k], float)
        J[k + "L"] = v
        J[k + "R"] = mirror(v)
    # tail chain: segment lengths + pitch angles (deg, negative = downwards)
    t = spec["tail"]
    p = J["tailBase"].copy()
    J["tail0"] = p.copy()
    for i, (L, a) in enumerate(zip(t["seg"], t["ang"])):
        a = np.radians(a)
        p = p + L * np.array([-np.cos(a), 0.0, np.sin(a)])
        J["tail%d" % (i + 1)] = p.copy()
    return J


def bone_table(spec):
    """(name, head joint, tail joint, parent)."""
    B = [("pelvis", "lumbosacral", "tailBase", None),
         ("spine1", "lumbosacral", "lumbarMid", "pelvis"),
         ("spine2", "lumbarMid", "thoraxRear", "spine1"),
         ("spine3", "thoraxRear", "chestMid", "spine2"),
         ("chest", "chestMid", "neckBase", "spine3"),
         ("neck1", "neckBase", "neckMid", "chest"),
         ("neck2", "neckMid", "occiput", "neck1"),
         ("head", "occiput", "nose", "neck2"),
         ("jaw", "jawHinge", "jawTip", "head")]
    for s in SIDES:
        B += [("ear" + s, "earBase" + s, "earTip" + s, "head"),
              ("scapula" + s, "scapTop" + s, "shoulder" + s, "chest"),
              ("humerus" + s, "shoulder" + s, "elbow" + s, "scapula" + s),
              ("radius" + s, "elbow" + s, "wrist" + s, "humerus" + s),
              ("metacarpus" + s, "wrist" + s, "mcp" + s, "radius" + s),
              ("fpaw" + s, "mcp" + s, "ftoe" + s, "metacarpus" + s),
              ("femur" + s, "hip" + s, "knee" + s, "pelvis"),
              ("tibia" + s, "knee" + s, "hock" + s, "femur" + s),
              ("metatarsus" + s, "hock" + s, "mtp" + s, "tibia" + s),
              ("hpaw" + s, "mtp" + s, "htoe" + s, "metatarsus" + s)]
    n = len(spec["tail"]["seg"])
    for i in range(n):
        B.append(("tail%d" % i, "tail%d" % i, "tail%d" % (i + 1), "pelvis" if i == 0 else "tail%d" % (i - 1)))
    return B


# ---------------------------------------------------------------------------
# primitive recipe
# ---------------------------------------------------------------------------
class Builder:
    def __init__(self, spec, J):
        self.spec, self.J, self.P = spec, J, []
        self.s = spec.get("scale", 1.0)          # blend radii scale with body size
        self.D = spec["dims"]

    def E(self, c, r, bone, group, k, along=None, up=Z, tag=""):
        R = basis(along, up) if along is not None else None
        self.P.append(sdf.ellipsoid(c, r, bone, group, k * self.s, R, tag))

    def C(self, a, b, ra, rb, bone, group, k, tag=""):
        self.P.append(sdf.rcone(a, b, ra, rb, bone, group, k * self.s, tag))

    def both(self, fn):
        """Call fn(side, mirror_fn) for L and R."""
        for s in SIDES:
            m = (lambda p: np.asarray(p, float)) if s == "L" else mirror
            fn(s, m)


def build_prims(spec, J):
    b = Builder(spec, J)
    D = b.D
    torso(b, J, D)
    neck_head(b, J, D)
    b.both(lambda s, m: forelimb(b, J, D, s, m))
    b.both(lambda s, m: hindlimb(b, J, D, s, m))
    tail(b, J, D)
    for extra in spec.get("extras", []):
        extra(b, J, D)
    return b.P


def off(p, d):
    return np.asarray(p, float) + np.asarray(d, float)


def torso(b, J, D):
    t = D["torso"]
    # ribcage: several overlapping ellipsoids give the deep keel + barrel
    for name, (anchor_a, anchor_b, u, dz, r, bone) in t["parts"].items():
        c = off(lerp(J[anchor_a], J[anchor_b], u), [0, 0, dz])
        axis = J[anchor_b] - J[anchor_a] if t.get("follow_spine", True) else [1, 0, 0]
        b.E(c, r, bone, "torso", t["k"].get(name, t["k"]["default"]), along=axis, tag=name)
    # paired masses (shoulder blade muscles, haunches, flanks)
    def paired(s, m):
        for name, (anchor, dxyz, r, along, bone, k) in t["paired"].items():
            c = off(J[anchor + s], m(dxyz) if s == "R" else dxyz)
            if isinstance(along, str):   # along a named bone direction, e.g. "scapTop>shoulder"
                a0, a1 = along.split(">")
                ax = J[a1 + s] - J[a0 + s]
            else:
                ax = m(along) if s == "R" else np.asarray(along, float)
            # paired masses on an axial bone (a cow's hip points on the pelvis) keep the bone's own name
            b.E(c, r, bone if bone in AXIAL_BONES else bone + s, "torso", k, along=ax, tag=name)
    b.both(paired)
    # continuous dorsal topline so neighbouring masses never leave a notch
    for (ja, jb, ra, rb, dz, bone) in t.get("topline", []):
        b.C(off(J[ja], [0, 0, dz]), off(J[jb], [0, 0, dz]), ra, rb, bone, "torso", t["k"]["default"] * 0.6, tag="topline")

    def paired_cones(s, m):
        for name, (a0, d0, a1, d1, ra, rb, bone, k) in t.get("paired_cones", {}).items():
            d0 = m(d0) if s == "R" else np.asarray(d0, float)
            d1 = m(d1) if s == "R" else np.asarray(d1, float)
            ja = J[a0 + s] if (a0 + s) in J else J[a0]
            jb = J[a1 + s] if (a1 + s) in J else J[a1]
            b.C(ja + d0, jb + d1, ra, rb, bone + s, "torso", k, tag=name)
    b.both(paired_cones)


def neck_head(b, J, D):
    n = D["neck"]
    if not n.get("no_cones"):
        b.C(J["neckBase"] + n["base_off"], J["neckMid"] + n["mid_off"], n["r"][0], n["r"][1], "neck1", "torso", n["k"])
        b.C(J["neckMid"] + n["mid_off"], J["occiput"] + n["top_off"], n["r"][1], n["r"][2], "neck2", "torso", n["k"])
    # laterally flattened neck sections (a horse neck is deep but narrow)
    for (u, dz, r) in n.get("sections", []):
        c = off(lerp(J["neckBase"], J["occiput"], u), [0, 0, dz])
        b.E(c, r, "neck1" if u < 0.5 else "neck2", "torso", n["k"], along=J["occiput"] - J["neckBase"], tag="neck")
    if "throat" in n:
        a, bb, ra, rb = n["throat"]
        b.C(lerp(J["neckBase"], J["neckMid"], a[0]) + a[1], lerp(J["neckMid"], J["occiput"], bb[0]) + bb[1], ra, rb,
            "neck2", "torso", n["k"])
    if "crest" in n:     # dorsal neck ridge (horse / pig)
        for (u, dz, r) in n["crest"]:
            c = off(lerp(J["neckBase"], J["occiput"], u), [0, 0, dz])
            b.E(c, r, "neck1" if u < 0.5 else "neck2", "torso", n["k"], along=J["occiput"] - J["neckBase"])

    h = D["head"]
    hd = J["nose"] - J["occiput"]
    # optional head-local offsets: (along, lateral, up-perpendicular) so that a tilted
    # head (horse) keeps forehead / jowls / nostrils where they belong
    HL = basis(hd) if h.get("local") else np.eye(3)
    loc = lambda d: HL @ np.asarray(d, float)
    for name, (u, dxyz, r, k, bone, *rest) in h["parts"].items():
        c = off(lerp(J["occiput"], J["nose"], u), loc(dxyz))
        along = rest[0] if rest else hd
        b.E(c, r, bone, "head", k, along=along, tag=name)
    for name, (u0, d0, u1, d1, ra, rb, k, bone) in h.get("cones", {}).items():
        b.C(off(lerp(J["occiput"], J["nose"], u0), loc(d0)), off(lerp(J["occiput"], J["nose"], u1), loc(d1)), ra, rb, bone, "head", k, tag=name)
    j = h["jaw"]
    b.C(off(J["jawHinge"], j["off0"]), off(J["jawTip"], j["off1"]), j["r"][0], j["r"][1], "jaw", "head", j["k"], tag="jaw")

    def paired(s, m):
        for name, (u, dxyz, r, k, along) in h["paired"].items():
            c = off(lerp(J["occiput"], J["nose"], u), loc(m(dxyz) if s == "R" else dxyz))
            ax = hd if along is None else (m(along) if s == "R" else np.asarray(along, float))
            b.E(c, r, "head", "head", k, along=ax, tag=name + s)
        e = h["ear"]
        base, tip = J["earBase" + s], J["earTip" + s]
        up = m(e["up"]) if s == "R" else np.asarray(e["up"], float)
        b.E(lerp(base, tip, 0.5), [np.linalg.norm(tip - base) * 0.5 + e["r"][0], e["r"][1], e["r"][2]],
            "ear" + s, "head", e["k"], along=tip - base, up=up, tag="ear" + s)
        if e.get("root"):
            b.E(lerp(base, tip, 0.12), e["root"], "ear" + s, "head", e["k"] * 2, along=tip - base, up=up)
    b.both(paired)


def _foot(b, J, s, m, F, joint_a, joint_b, bone, D):
    """Paw with toes, or a hoof."""
    a, t = J[joint_a + s], J[joint_b + s]
    kind = D["foot"]["kind"]
    fd = D["foot"]
    if kind == "paw":
        c = off(lerp(a, t, fd["pad_u"]), [0, 0, fd["pad_dz"]])
        b.E(c, fd["pad_r"], bone + s, "limbs", fd["k"], along=t - a, tag="paw")
        for i, (dx, dy) in enumerate(fd["toes"]):
            dy = dy if s == "L" else -dy
            tc = np.array([t[0] + dx, t[1] + dy, fd["toe_r"][2] + 0.001])
            b.E(tc, fd["toe_r"], bone + s, "limbs", fd["toe_k"], along=[1, 0, 0], tag="toe")
    else:
        # hoof: slanted round cone ending on the ground + coronet band
        tip = np.array([t[0], t[1], fd["sole_z"]])
        heel = off(tip, [-fd["length"], 0, 0])
        top = lerp(a, t, fd["coronet_u"])
        b.C(top, lerp(tip, heel, 0.45) + [0, 0, fd["hoof_r"][1] * 0.6], fd["hoof_r"][0], fd["hoof_r"][1],
            bone + s, "limbs", fd["k"], tag="hoof")
        if kind == "cloven":
            for dy in (fd["claw_dy"], -fd["claw_dy"]):
                cc = off(tip, [-fd["length"] * 0.35, dy, fd["claw_r"][2]])
                b.E(cc, fd["claw_r"], bone + s, "limbs", fd["toe_k"], along=[1, 0, -0.15], tag="claw")
        else:
            b.E(off(lerp(tip, heel, 0.5), [0, 0, fd["base_r"][2]]), fd["base_r"], bone + s, "limbs", fd["toe_k"],
                along=[1, 0, 0], tag="hoofbase")


def forelimb(b, J, D, s, m):
    L = D["fore"]
    g = lambda n: J[n + s]
    for name, (j0, j1, u0, u1, ra, rb, bone, k, dxyz) in L["cones"].items():
        d = m(dxyz) if s == "R" else np.asarray(dxyz, float)
        b.C(lerp(g(j0), g(j1), u0) + d, lerp(g(j0), g(j1), u1) + d, ra, rb, bone + s, "limbs", k, tag=name)
    for name, (j0, j1, u, dxyz, r, bone, k) in L["bulges"].items():
        d = m(dxyz) if s == "R" else np.asarray(dxyz, float)
        b.E(lerp(g(j0), g(j1), u) + d, r, bone + s, "limbs", k, along=g(j1) - g(j0), tag=name)
    _foot(b, J, s, m, L, "mcp", "ftoe", "fpaw", D)


def hindlimb(b, J, D, s, m):
    L = D["hind"]
    g = lambda n: J[n + s]
    for name, (j0, j1, u0, u1, ra, rb, bone, k, dxyz) in L["cones"].items():
        d = m(dxyz) if s == "R" else np.asarray(dxyz, float)
        b.C(lerp(g(j0), g(j1), u0) + d, lerp(g(j0), g(j1), u1) + d, ra, rb, bone + s, "limbs", k, tag=name)
    for name, (j0, j1, u, dxyz, r, bone, k) in L["bulges"].items():
        d = m(dxyz) if s == "R" else np.asarray(dxyz, float)
        b.E(lerp(g(j0), g(j1), u) + d, r, bone + s, "limbs", k, along=g(j1) - g(j0), tag=name)
    _foot(b, J, s, m, L, "mtp", "htoe", "hpaw", D)


def tail(b, J, D):
    t = D["tail"]
    n = len(b.spec["tail"]["seg"])
    rad = np.interp(np.arange(n + 1), [0, n], t["r"]) if len(t["r"]) == 2 else np.asarray(t["r"])
    for i in range(n):
        if i < t.get("skip", 0):
            continue
        b.C(J["tail%d" % i], J["tail%d" % (i + 1)], rad[i], rad[i + 1], "tail%d" % i, "tail", t["k"], tag="tail")


def build(spec):
    J = build_joints(spec)
    return J, bone_table(spec), build_prims(spec, J)


# ---------------------------------------------------------------------------
# species extras
# ---------------------------------------------------------------------------
def mane(b, J, D):
    """Mane: a thin ridge of flattened ellipsoids along the top of the neck."""
    m = D["mane"]
    for i in range(m["n"]):
        u = m["u0"] + (m["u1"] - m["u0"]) * i / (m["n"] - 1)
        # mane falls to the (horse's) right side of the crest
        c = off(lerp(J["neckBase"], J["occiput"], u), [0, m.get("side", 0.0), m["dz"](u) - m.get("drop", 0.0)])
        bone = "neck1" if u < 0.5 else "neck2"
        b.E(c, m["r"], bone, "torso", m["k"], along=J["occiput"] - J["neckBase"], tag="mane")
    # forelock
    fl = m.get("forelock")
    if fl:
        b.E(off(J["occiput"], fl[0]), fl[1], "head", "head", m["k"], along=J["nose"] - J["occiput"], tag="mane")


def tail_hair(b, J, D):
    """Horse tail: hair volume hanging from the dock, following the tail chain."""
    t = D["tailhair"]
    n = len(b.spec["tail"]["seg"])
    i0 = t.get("from_seg", 1)
    for i in range(max(1, i0), n + 1):
        a, c = J["tail%d" % (i - 1)], J["tail%d" % i]
        f = (i - i0) / max(n - i0, 1)
        # hair fans out, then tapers to a point at the tip
        rad = lambda ff: (t["r0"] + (t["r1"] - t["r0"]) * min(1.0, 1.6 * ff)) * (1.0 - 0.6 * max(0.0, ff - 0.7) / 0.3)
        f0 = (i - 1 - i0) / max(n - i0, 1)
        b.C(a, c, rad(max(f0, 0.0)), rad(f), "tail%d" % (i - 1), "tail", t["k"] * 0.5, tag="tailhair")
    # the skirt of long hair below the dock
    last = J["tail%d" % n]
    for j, (dz, r) in enumerate(t["skirt"]):
        b.E(off(last, [-0.02 * j * b.s, 0, -dz]), r, "tail%d" % (n - 1), "tail", t["k"], along=[0.15, 0, -1], tag="tailhair")

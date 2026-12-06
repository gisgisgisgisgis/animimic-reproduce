"""Shared steps of the hand-placed rigs with motion priors (blender_camel_rig_prior.py, blender_dog_rig_prior.py), run
inside Blender. An animal's script places the bones from anatomy, names its mouth line and its ranges of motion, and
calls these in order:

  mesh = Mesh(src_glb)                   import the frame-0 mesh (an image-to-3D mesh, every triangle has its own corners)
  cut_mouth(mesh, frame, ...)            open the mouth along a mouth line; lower lip moved GAP down so nothing re-welds it
  bones = Bones(); bones.bone(...)       skeleton, in Blender axes (x, y, z up)
  limits, roll = ranges(bones, ...)      range of motion per joint (hinge / ball), relative to the rest pose
  rig = armature_and_weights(...)        armature, Blender's automatic (heat) weights on the welded mesh, 4 per vertex
  mouth = mouth_interior(...)            a shrunken copy of the muzzle that hides the inside of the head
  add_constraints(rig, limits); export(...)

Angles are relative to the rest pose. Hinge flexion is measured from a straight limb: 0 = the child bone continues the
parent bone. No vertex is added, removed or reordered, so a sequence's tracks, depth, camera and baked texture made for
the same frame-0 mesh stay valid.
"""
import json
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector as V
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

GAP = 4e-4  # lip separation, fraction of the model size (the pipeline welds within 1e-5)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Frame:
    """An origin and three axes: forward (s), left (l), up (h)."""

    def __init__(self, origin, fwd, left, up):
        self.o, self.f, self.l, self.u = (np.asarray(x, float) for x in (origin, fwd, left, up))

    def pt(self, s, l, h):
        return tuple(self.o + s * self.f + l * self.l + h * self.u)

    def coords(self, p):
        d = np.atleast_2d(p) - self.o
        return d @ self.f, d @ self.l, d @ self.u


def head_frame(atlas, tip):
    """Forward along atlas -> tip, left = world up x forward, up = forward x left."""
    ax = unit(np.asarray(tip, float) - np.asarray(atlas, float))
    lat = unit(np.cross([0, 0, 1.0], ax))
    return Frame(atlas, ax, lat, np.cross(ax, lat))


class Mesh:
    def __init__(self, src_glb):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=src_glb)
        self.obj = next(o for o in bpy.data.objects if o.type == "MESH")
        self.me = self.obj.data
        co = np.empty(len(self.me.vertices) * 3)
        self.me.vertices.foreach_get("co", co)
        self.co = co.reshape(-1, 3)
        self.faces = np.array([p.vertices[:] for p in self.me.polygons])
        assert self.faces.shape[1] == 3, "expects a triangle mesh"
        _, wid = np.unique(np.round(self.co / 1e-6).astype(np.int64), axis=0, return_inverse=True)
        self.wid = wid.ravel()
        self.wpos = np.zeros((self.wid.max() + 1, 3))
        self.wpos[self.wid] = self.co
        self.wfaces = self.wid[self.faces]
        self._bvh = None

    def depth(self, p):
        """> 0 inside the closed (welded, uncut) surface."""
        if self._bvh is None:
            self._bvh = BVHTree.FromPolygons(self.wpos.tolist(), self.wfaces.tolist())
        loc, nor, _, dist = self._bvh.find_nearest(V(p))
        return dist if (V(p) - loc).dot(nor) < 0 else -dist


def cut_mouth(mesh, frame, s_corner, mouth_height, l_max, gap=GAP, corner_margin=0.004, line_tol=None):
    """Faces in front of the mouth corners (s > s_corner) and below the mouth line (h < mouth_height(s)) are the lower
    lip. Edges between lower and upper faces, both ends in front of s_corner + corner_margin, form the cut. The cut runs
    along triangle edges and zigzags, which an open mouth would show as teeth, so every vertex on it (corners included)
    moves along the frame's up axis onto the smooth mouth line; then the lower lip's copies move `gap` down.
    line_tol: cut only boundary edges within this distance of the mouth line (a wide face, where the sides of the
    lower-lip region also border upper faces and must stay joined)."""
    co, faces, wid, wpos, wfaces = mesh.co, mesh.faces, mesh.wid, mesh.wpos, mesh.wfaces
    fs, fl, fh = frame.coords(wpos[wfaces].mean(1))
    lower = (fs > s_corner) & (fh < mouth_height(fs)) & (np.abs(fl) < l_max)
    edge_faces = {}
    for f, tri in enumerate(wfaces):
        for k in range(3):
            edge_faces.setdefault(tuple(sorted((tri[k], tri[(k + 1) % 3]))), []).append(f)
    def near_line(e):
        es, _, eh = frame.coords(wpos[list(e)])
        return line_tol is None or np.abs(eh - mouth_height(es)).max() < line_tol

    slit = [e for e, fl2 in edge_faces.items()
            if len(fl2) == 2 and lower[fl2[0]] != lower[fl2[1]]
            and frame.coords(wpos[list(e)])[0].min() > s_corner + corner_margin and near_line(e)]
    degree = {}
    for e in slit:
        for v in e:
            degree[v] = degree.get(v, 0) + 1
    cut = {v for v, d in degree.items() if d >= 2}  # the two ends stay joined: the mouth corners
    assert len(slit) > 10 and sum(d == 1 for d in degree.values()) == 2, "the mouth line is not one open curve"
    used_upper = set(faces[~lower].ravel().tolist())
    moved = sorted({int(i) for f in np.where(lower)[0] for i in faces[f] if wid[i] in cut})
    assert not used_upper.intersection(moved), "a vertex is shared by both lips; cannot cut without adding vertices"
    on_line = np.isin(wid, list(degree))
    before = np.cross(co[faces[:, 1]] - co[faces[:, 0]], co[faces[:, 2]] - co[faces[:, 0]])
    ls, _, lh = frame.coords(co[on_line])
    snap = np.abs(mouth_height(ls) - lh)
    co[on_line] += (mouth_height(ls) - lh)[:, None] * frame.u
    after = np.cross(co[faces[:, 1]] - co[faces[:, 0]], co[faces[:, 2]] - co[faces[:, 0]])
    flipped = int(((before * after).sum(1) <= 0).sum())
    print(f"mouth line: {int(on_line.sum())} vertex copies moved onto it, by up to {snap.max():.4f}; "
          f"{flipped} faces flipped")
    assert flipped == 0, "snapping the cut onto the mouth line flipped faces"
    co[moved] -= gap * frame.u
    mesh.me.vertices.foreach_set("co", co.ravel())
    mesh.me.update()
    print(f"mouth: {len(slit)} cut edges, {len(moved)} lower-lip vertex copies moved by {gap}")
    return {"cut_edges": len(slit), "moved": len(moved), "snap_max": float(snap.max())}


class Bones:
    def __init__(self):
        self.d = {}  # name: (head, tail, parent)

    def bone(self, name, head, tail, parent):
        self.d[name] = (V(head), V(tail), parent)

    def chain(self, names, points, parent):
        for name, head, tail in zip(names, points, points[1:]):
            self.bone(name, head, tail, parent)
            parent = name

    def direction(self, name):
        h, t, _ = self.d[name]
        return unit(np.array(t) - np.array(h))


def resample(points, n):
    """n equal-length pieces along a polyline: n + 1 points."""
    p = np.asarray(points, float)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    out = []
    for t in np.linspace(0, cum[-1], n + 1):
        i = min(np.searchsorted(cum, t, side="right") - 1, len(seg) - 1)
        out.append(tuple(p[i] + (t - cum[i]) / seg[i] * (p[i + 1] - p[i])))
    return out


def ranges(bones, hinge, ball, joints, root, toward, axis_for):
    """hinge: name -> (flexion direction key, flexion range from straight in degrees or None, extension allowed past
    the rest pose (or the symmetric range when the range is None), off-axis degrees). `toward[key]` is the direction
    the bone's far end moves when the joint flexes; `axis_for(name)` the left-right axis the hinge turns about; a
    direction key of "down" (the jaw) measures flexion from the rest pose instead of from a straight limb.
    ball: name -> largest turn in degrees. Returns (limits for joint_limits.json in glTF axes, hinge axis per bone)."""
    assert set(hinge) | set(ball) | {root} == set(joints), set(joints) ^ (set(hinge) | set(ball) | {root})
    limits, roll_axis = {}, {}
    for name, (flex, rng, sym, off) in hinge.items():
        lat = axis_for(name)
        d = bones.direction(name)
        n = unit(lat - (lat @ d) * d)  # hinge axis, perpendicular to the bone
        sgn = 1.0 if np.cross(n, d) @ toward[flex] > 0 else -1.0  # +1: a positive turn about n flexes
        if rng is None:
            lo, hi, rest = -sym, sym, None
        else:
            p = bones.direction(bones.d[name][2]) if flex != "down" else d
            p_ = unit(p - (p @ n) * n)
            d_ = unit(d - (d @ n) * n)
            rest = 0.0 if flex == "down" else math.degrees(math.atan2(n @ np.cross(p_, d_), p_ @ d_)) * sgn
            fmin, fmax = min(rng[0], rest - 3), max(rng[1], rest + 3)
            if sym:  # do not let a joint extend more than `sym` past the rest pose
                fmin = max(fmin, min(rest - sym, rest - 3))
            lo, hi = sorted((sgn * (fmin - rest), sgn * (fmax - rest)))
        limits[name] = {"type": "hinge", "axis": [n[0], n[2], -n[1]], "lo_deg": round(lo, 2), "hi_deg": round(hi, 2),
                        "off_deg": off, "flexion": flex, "flex_sign": int(sgn),
                        **({} if rest is None else {"rest_flexion_deg": round(rest, 1)})}
        roll_axis[name] = n
    for name, mx in ball.items():
        limits[name] = {"type": "ball", "max_deg": mx}
    return limits, roll_axis


def armature_and_weights(mesh, bones, roll_axis, joints, rig_name, fold, helpers):
    """Armature from `bones`; automatic (heat) weights on a welded copy of the mesh (the mouth cut stays open); `fold`
    (W, welded positions, name index) moves the weight of the weight-only `helpers` onto real joints; at most 4 joints
    per vertex; weights copied back to the mesh's own vertices by position."""
    src, me, names = mesh.obj, mesh.me, list(bones.d)
    welded = src.copy()
    welded.data = src.data.copy()
    bpy.context.collection.objects.link(welded)
    bm = bmesh.new()
    bm.from_mesh(welded.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    open_edges = sum(not e.is_manifold for e in bm.edges)
    bm.to_mesh(welded.data)
    bm.free()
    print(f"welded copy: {len(welded.data.vertices)} vertices, {open_edges} open edges (the mouth cut, twice)")

    arm = bpy.data.armatures.new(rig_name)
    rig = bpy.data.objects.new(rig_name, arm)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (head, tail, _) in bones.d.items():
        e = arm.edit_bones.new(name)
        e.head, e.tail = head, tail
        if name in roll_axis:  # local X = hinge axis, so Limit Rotation's X is the hinge
            e.align_roll(V(np.cross(roll_axis[name], bones.direction(name))))
    for name, (head, _, parent) in bones.d.items():
        if parent:
            e = arm.edit_bones[name]
            e.parent = arm.edit_bones[parent]
            e.use_connect = (bones.d[parent][1] - head).length < 1e-6
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    welded.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    W = np.zeros((len(welded.data.vertices), len(names)))
    col = {g.index: names.index(g.name) for g in welded.vertex_groups if g.name in names}
    for v in welded.data.vertices:
        for g in v.groups:
            if g.group in col:
                W[v.index, col[g.group]] = g.weight
    assert (W.sum(1) > 0).all(), "heat weighting left vertices without weights"
    wco = np.array([v.co[:] for v in welded.data.vertices])
    ix = names.index
    fold(W, wco, ix)
    W[:, [ix(h) for h in helpers]] = 0
    W /= W.sum(1, keepdims=True)
    np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1)
    W /= W.sum(1, keepdims=True)
    bpy.ops.object.mode_set(mode="EDIT")
    for h in helpers:
        arm.edit_bones.remove(arm.edit_bones[h])
    bpy.ops.object.mode_set(mode="OBJECT")

    kd = KDTree(len(wco))
    for i, c in enumerate(wco):
        kd.insert(c, i)
    kd.balance()
    near = np.array([kd.find(v.co)[1] for v in me.vertices])
    for name in joints:
        g = src.vertex_groups.new(name=name)
        w = W[near, ix(name)]
        for i in np.where(w > 0)[0]:
            g.add([int(i)], float(w[i]), "REPLACE")
    src.parent = rig
    src.modifiers.new("Armature", "ARMATURE").object = rig
    bpy.data.objects.remove(welded)
    return rig


def mouth_interior(mesh, frame, s_corner, mouth_height, rig, cap_l, cap_h, band, upper_bone="head", lower_bone="jaw",
                   tries=((0.85, 0.003), (0.8, 0.004), (0.7, 0.006), (0.6, 0.006), (0.5, 0.006)), cap_s_max=np.inf):
    """The cut wraps around the muzzle, so an open mouth would show the background through both sides. A shrunken copy
    of the muzzle (one piece, not cut) sits inside it; its upper part follows `upper_bone` and its lower part
    `lower_bone`, blended across the mouth line over `band`, so it stretches when the mouth opens (cap_s_max: leave out
    the muzzle in front of the mouth, e.g. a nose that reaches below the mouth line). It belongs in the
    .blend and the asset glb, not in rigged.glb: the fit does not need it, and it would add unstretched edges to the
    stretch statistics."""
    wpos, wfaces = mesh.wpos, mesh.wfaces
    cs, cl, ch = frame.coords(wpos)
    cap_v = (cs > s_corner - 0.012) & (cs < cap_s_max) & (np.abs(cl) < cap_l) & (ch > cap_h[0]) & (ch < cap_h[1])
    cap_f = np.where(cap_v[wfaces].all(1))[0]
    used = np.unique(wfaces[cap_f])
    remap = -np.ones(len(wpos), int)
    remap[used] = np.arange(len(used))
    s_, l_, h_ = cs[used], cl[used], ch[used]
    hc = mouth_height(s_)
    for shrink, back in tries:
        P = frame.o + (s_ - back)[:, None] * frame.f + (shrink * l_)[:, None] * frame.l \
            + (hc + shrink * (h_ - hc))[:, None] * frame.u
        if min(mesh.depth(p) for p in P) > 0.0015:
            break
    b = np.clip((hc - h_) / band + 0.5, 0, 1)
    b = b * b * (3 - 2 * b)  # 0 above the mouth line, 1 below it
    mouth_me = bpy.data.meshes.new("mouth_interior")
    mouth_me.from_pydata(P.tolist(), [], remap[wfaces[cap_f]].tolist())
    mouth = bpy.data.objects.new("mouth_interior", mouth_me)
    bpy.context.collection.objects.link(mouth)
    pink = bpy.data.materials.new("mouth")
    pink.diffuse_color = (0.45, 0.12, 0.13, 1)
    pink.use_nodes = True
    pink.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.45, 0.12, 0.13, 1)
    mouth_me.materials.append(pink)
    for bone_name, wv in ((upper_bone, 1 - b), (lower_bone, b)):
        g = mouth.vertex_groups.new(name=bone_name)
        for i in np.where(wv > 0)[0]:
            g.add([int(i)], float(wv[i]), "REPLACE")
    mouth.parent = rig
    mouth.modifiers.new("Armature", "ARMATURE").object = rig
    print(f"mouth interior: {len(P)} vertices, {len(cap_f)} faces, shrink {shrink}, pulled back {back}, "
          f"deepest point {max(mesh.depth(p) for p in P):.4f}, shallowest {min(mesh.depth(p) for p in P):.4f}")
    return mouth


def mouth_bag(mesh, frame, center, radii, mouth_height, rig, band, upper_bone="head", lower_bone="jaw", margin=0.002):
    """A closed mouth interior: an ellipsoid inside the muzzle (center and radii in the frame's s, l, h), shrunk until
    every point is at least `margin` inside the surface. Like mouth_interior, its upper part follows `upper_bone` and
    its lower part `lower_bone`, blended across the mouth line over `band`; being closed, it hides the inside of the head
    from every side, for a muzzle that a shrunken copy of the surface cannot fill (the dog's nose reaches below the
    mouth line). For the .blend and the asset glb only."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)
    unit_pts = np.array([v.co[:] for v in bm.verts])
    tris = bmesh.ops.triangulate(bm, faces=bm.faces[:])["faces"]
    faces = [[v.index for v in f.verts] for f in tris]
    bm.free()
    for k in np.linspace(1.0, 0.3, 15):
        r = np.asarray(radii, float) * k
        sl = center[0] + unit_pts[:, 0] * r[0]
        ll = center[1] + unit_pts[:, 1] * r[1]
        hl = center[2] + unit_pts[:, 2] * r[2]
        P = frame.o + sl[:, None] * frame.f + ll[:, None] * frame.l + hl[:, None] * frame.u
        dep = np.array([mesh.depth(p) for p in P])
        if dep.min() > margin:
            break
    hc = mouth_height(sl)
    b = np.clip((hc - hl) / band + 0.5, 0, 1)
    b = b * b * (3 - 2 * b)  # 0 above the mouth line, 1 below it
    me = bpy.data.meshes.new("mouth_interior")
    me.from_pydata(P.tolist(), [], faces)
    bag = bpy.data.objects.new("mouth_interior", me)
    bpy.context.collection.objects.link(bag)
    pink = bpy.data.materials.new("mouth")
    pink.diffuse_color = (0.45, 0.12, 0.13, 1)
    pink.use_nodes = True
    pink.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.45, 0.12, 0.13, 1)
    me.materials.append(pink)
    for bone_name, wv in ((upper_bone, 1 - b), (lower_bone, b)):
        g = bag.vertex_groups.new(name=bone_name)
        for i in np.where(wv > 0)[0]:
            g.add([int(i)], float(wv[i]), "REPLACE")
    bag.parent = rig
    bag.modifiers.new("Armature", "ARMATURE").object = rig
    print(f"mouth bag: radii {np.round(r, 4).tolist()} (scale {k:.2f}), {len(P)} vertices, "
          f"shallowest point {dep.min():.4f} inside")
    return bag


def add_constraints(rig, limits):
    """Limit Rotation constraints for animating the rig in Blender (local X is the hinge axis)."""
    for name, L in limits.items():
        pb = rig.pose.bones[name]
        pb.rotation_mode = "XYZ"
        c = pb.constraints.new("LIMIT_ROTATION")
        c.owner_space = "LOCAL"
        c.use_limit_x = c.use_limit_y = c.use_limit_z = True
        if L["type"] == "hinge":
            c.min_x, c.max_x = math.radians(L["lo_deg"]), math.radians(L["hi_deg"])
            c.min_y = c.min_z = -math.radians(L["off_deg"])
            c.max_y = c.max_z = math.radians(L["off_deg"])
        else:
            c.min_x = c.min_y = c.min_z = -math.radians(L["max_deg"])
            c.max_x = c.max_y = c.max_z = math.radians(L["max_deg"])


def joints_outside(mesh, bones, joints):
    bvh = BVHTree.FromObject(mesh.obj, bpy.context.evaluated_depsgraph_get())
    out = []
    for name in joints:
        loc, nor, _, dist = bvh.find_nearest(bones.d[name][0])
        if (bones.d[name][0] - loc).dot(nor) >= 0:
            out.append((name, round(dist, 4)))
    return out


def _export(path, objects, rig):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True, export_yup=True,
                              export_animations=False, export_skins=True, export_influence_nb=4,
                              export_def_bones=False, export_materials="EXPORT", export_morph=False,
                              export_normals=True, export_texcoords=True)


def export(out_dir, mesh, rig, mouth, limits, joints, script, asset_name, blend_name):
    """rigged.glb (for run_animamimic.py), <asset_name> (with the mouth interior), joint_limits.json, <blend_name>."""
    _export(out_dir / "rigged.glb", [mesh.obj], rig)
    _export(out_dir / asset_name, [mesh.obj, mouth], rig)
    json.dump({"note": f"range of motion per joint, relative to the rest pose ({script}); "
                       "hinge: rotation about `axis` (glTF axes, same as rigged.glb) limited to [lo_deg, hi_deg], plus "
                       "at most off_deg about any other axis; ball: at most max_deg about any axis; joints not listed "
                       "are free",
               "joints": limits}, open(out_dir / "joint_limits.json", "w"), indent=1)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / blend_name))
    blend1 = out_dir / (blend_name + "1")
    if blend1.exists():
        blend1.unlink()
    for name, L in limits.items():
        if L["type"] == "hinge":
            print(f"  {name:13s} flexion {L['flexion']:4s} rest {L.get('rest_flexion_deg', '-')!s:>6} "
                  f"range [{L['lo_deg']:7.1f}, {L['hi_deg']:6.1f}] off {L['off_deg']}")
    print(f"wrote {out_dir}: {len(joints)} joints, {len(mesh.me.vertices)} vertices")

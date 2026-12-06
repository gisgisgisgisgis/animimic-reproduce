"""Build a self-made mesh (selfmesh.py npz) in Blender: mesh with vertex colours by part, armature, skin weights.
Optionally pose it and render stills with Cycles on the CPU (no GPU use, safe next to the EEG experiments).

  Blender -b --factory-startup --python scripts/selfmesh/blender_selfmesh.py -- <npz> --renders <out_prefix> \
      [--poses rest,jaw,eyes,jaw_eyes,ears] [--view head34|side|front|body34] [--save <blend>]
Pose angles: jaw opens 30 deg; upper lids turn down `close` deg about the fissure axis, lower lids up 0.35x that.
"""
import math
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
npz = argv[0]
opt = {argv[i][2:]: argv[i + 1] for i in range(1, len(argv) - 1, 2)}
d = np.load(npz)
verts, faces, tags, W = d["verts"], d["faces"], d["tags"], d["W"]
names = [str(n) for n in d["bone_names"]]
heads, tails, parents = d["bone_heads"], d["bone_tails"], d["bone_parents"]
if "model" in opt:  # fitted npz shown in the animal's own frame (x forward, z up) for inspection
    R_, t_, s_ = d["transform_R"], d["transform_t"], float(d["transform_s"])
    inv = lambda X: (np.asarray(X) - t_) @ R_ / s_
    verts, heads, tails = d["model_verts"], inv(heads), inv(tails)
elif "world" in opt:  # npz in glTF axes (y up) -> Blender axes (z up); the glTF export converts back
    to_b = lambda X: np.stack([X[:, 0], -X[:, 2], X[:, 1]], 1)
    verts, heads, tails = to_b(verts), to_b(heads), to_b(tails)
COL = {0: (0.86, 0.78, 0.62), 1: (0.35, 0.06, 0.07), 2: (0.85, 0.42, 0.45), 3: (0.92, 0.9, 0.86),
       4: (0.30, 0.17, 0.08), 5: (0.02, 0.02, 0.02), 6: (0.18, 0.12, 0.1), 7: (0.05, 0.04, 0.04), 8: (0.16, 0.11, 0.1)}

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
me = bpy.data.meshes.new("selfmesh")
me.from_pydata([tuple(v) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
me.update()
ob = bpy.data.objects.new("selfmesh", me)
sc.collection.objects.link(ob)
attr = me.color_attributes.new("part", "FLOAT_COLOR", "POINT")
cols = np.array([COL[int(t)] + (1.0,) for t in tags], np.float32)
attr.data.foreach_set("color", cols.ravel())
for p in me.polygons:
    p.use_smooth = True

arm = bpy.data.armatures.new("rig")
rig = bpy.data.objects.new("rig", arm)
sc.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for i, n in enumerate(names):
    e = arm.edit_bones.new(n)
    e.head, e.tail = Vector(heads[i]), Vector(tails[i])
    dvec = np.asarray(tails[i]) - np.asarray(heads[i])
    e.align_roll((0, 0, 1) if abs(dvec[2]) < 0.8 * np.linalg.norm(dvec) else (1, 0, 0))
for i, n in enumerate(names):
    if parents[i] >= 0:
        arm.edit_bones[n].parent = arm.edit_bones[names[parents[i]]]
bpy.ops.object.mode_set(mode="OBJECT")
for j, n in enumerate(names):
    g = ob.vertex_groups.new(name=n)
    nz = np.nonzero(W[:, j] > 0)[0]
    wr = np.round(W[nz, j], 3)
    for w in np.unique(wr):
        g.add(nz[wr == w].tolist(), float(w), "REPLACE")
ob.parent = rig
ob.modifiers.new("Armature", "ARMATURE").object = rig

mat = bpy.data.materials.new("part")
mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
if "uv" in d.files and "texture" in opt:  # baked atlas (atlas_npz.py): UVs per corner + the image as base colour
    uvl = me.uv_layers.new(name="UVMap")
    loop_uv = d["uv"][np.array([lp.vertex_index for lp in me.loops])]
    uvl.data.foreach_set("uv", loop_uv.astype(np.float32).ravel())
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = bpy.data.images.load(opt["texture"])
    nt.links.new(tx.outputs["Color"], bsdf.inputs["Base Color"])
else:
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "part"
    nt.links.new(at.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.6
ob.data.materials.append(mat)


def pose(name):
    close = float(opt.get("close", 30))
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0, 0, 0)
    if "jaw" in name:
        rig.pose.bones["jaw"].rotation_euler = (math.radians(float(opt.get("jaw_deg", -30))), 0, 0)
    if "eyes" in name:
        for s in "LR":
            rig.pose.bones["lidU" + s].rotation_euler = (0, math.radians(close), 0)
            rig.pose.bones["lidD" + s].rotation_euler = (0, -math.radians(0.35 * close), 0)
    if "ears" in name:
        for s, sg in (("L", 1), ("R", -1)):
            rig.pose.bones["ear" + s].rotation_euler = (0, 0, math.radians(35 * sg))
    bpy.context.view_layer.update()


def camera(view):
    H = np.asarray(heads[names.index("head")])
    T = np.asarray(tails[names.index("head")])
    hc = 0.5 * (H + T)
    size = np.ptp(verts, 0).max()
    if view.startswith("head"):
        tgt, dist = hc + np.array([0, 0, -0.008]), float(opt.get("head_dist", 0.16)) * size / 0.33
        dirs = {"head34": (1.0, 0.85, 0.25), "headside": (0.05, 1.0, 0.1), "headfront": (1.0, 0.05, 0.15),
                "headbelow": (0.8, 0.3, -0.5)}[view]
    else:
        tgt, dist = verts.mean(0), float(opt.get("body_dist", 1.25)) * size
        dirs = {"body34": (0.9, 0.9, 0.35), "side": (0.0, 1.0, 0.15), "front": (1.0, 0.0, 0.1)}[view]
    dvec = np.asarray(dirs, float)
    dvec /= np.linalg.norm(dvec)
    cam = bpy.data.objects.get("cam") or bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    if cam.name not in sc.collection.objects:
        sc.collection.objects.link(cam)
    cam.location = Vector(tgt + dist * dvec)
    look = Vector(tgt) - cam.location
    cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 50
    sc.camera = cam


def render(path):
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = int(opt.get("samples", 24))
    sc.cycles.use_denoising = True
    sc.render.resolution_x = sc.render.resolution_y = int(opt.get("res", 420))
    sc.render.film_transparent = False
    if sc.world is None:
        sc.world = bpy.data.worlds.new("w")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.9
    if not bpy.data.objects.get("sun"):
        L = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        L.data.energy = 3.0
        L.rotation_euler = (math.radians(40), math.radians(10), math.radians(-30))
        sc.collection.objects.link(L)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


if "renders" in opt:
    for view in opt.get("views", "head34").split(","):
        camera(view)
        for p in opt.get("poses", "rest,jaw,eyes").split(","):
            pose(p)
            render(f"{opt['renders']}_{view}_{p}.png")
            print("rendered", view, p)
if "save" in opt:
    pose("rest")
    bpy.ops.wm.save_as_mainfile(filepath=opt["save"])
if "export" in opt:  # rigged.glb for run_animamimic.py (same settings as scripts/real/prior_rig.py)
    pose("rest")
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.export_scene.gltf(filepath=opt["export"], export_format="GLB", use_selection=True, export_yup=True,
                              export_animations=False, export_skins=True, export_influence_nb=4,
                              export_def_bones=False, export_materials="EXPORT", export_morph=False,
                              export_normals=True, export_texcoords=True)
    print("exported", opt["export"])

"""Hand-placed anatomical rig (39 joints) for the TRELLIS.2 camel, built and skinned in Blender instead of UniRig.

Joint positions come from camel anatomy and from cross-section centres of each limb on this mesh, in Blender's frame
(x forward, y left, z up; the glTF frame is x, z, -y), so the numbers only fit data/real_camel_trellis2. The trunk gets
few joints because it barely bends in the clip: one rib cage, no belly or chest joint. Two helper bones (belly, sternum)
exist only while computing the weights and are then folded into the rib cage and the abdomen. Weights are Blender's
automatic (heat) weights on the welded mesh, at most 4 per vertex, copied back to the split vertices by position, so
the mesh in rigged.glb equals the one UniRig's merge would write and tracks, depth, camera and baked texture carry over.

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python scripts/real/blender_camel_rig.py -- \
      data/real_camel_trellis2/input_baked.glb data/real_camel_trellis2_blender/rigged.glb
Tested with Blender 5.2.
"""
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector as V
from mathutils.kdtree import KDTree

src_glb, out_glb = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src_glb)
src = next(o for o in bpy.data.objects if o.type == "MESH")

BONES = {}  # name: (head, tail, parent)


def bone(name, head, tail, parent):
    BONES[name] = (V(head), V(tail), parent)


def chain(names, points, parent):
    for name, head, tail in zip(names, points, points[1:]):
        bone(name, head, tail, parent)
        parent = name


chain(["pelvis", "lumbar1", "lumbar2", "thorax", "withers", "neck1", "neck2", "neck3", "neck4", "neck5", "head"],
      [(-.36, -.098, .145), (-.26, -.083, .17), (-.185, -.068, .18), (-.11, -.053, .183), (.07, -.015, .165),
       (.165, .008, .095), (.23, .037, .07), (.30, .07, .085), (.345, .095, .14), (.36, .105, .205), (.372, .112, .27),
       (.485, .19, .295)], None)
bone("hump_r", (-.24, -.088, .24), (-.265, -.097, .365), "lumbar1")
bone("hump_f", (0, -.027, .235), (-.01, -.03, .325), "thorax")
chain(["tail1", "tail2", "tail3", "tail4"],
      [(-.43, -.112, .145), (-.459, -.117, .09), (-.469, -.12, .035), (-.475, -.121, -.015), (-.481, -.122, -.085)], "pelvis")
for s, pts in (("R", [(.09, -.055, .17), (.165, -.055, .06), (.125, -.058, 0), (.167, -.045, -.19), (.2, -.013, -.3),
                      (.212, -.009, -.325), (.265, .005, -.333)]),
               ("L", [(.07, .02, .17), (.125, .055, .06), (.045, .052, 0), (-.042, .043, -.195), (-.113, .032, -.3),
                      (-.122, .034, -.332), (-.085, .045, -.358)])):
    chain([f"{b}_{s}" for b in ("scapula", "humerus", "radius", "metacarpus", "pastern_f", "toe_f")], pts, "withers")
for s, pts in (("R", [(-.365, -.151, .11), (-.352, -.157, -.035), (-.458, -.155, -.175), (-.440, -.178, -.303),
                      (-.425, -.184, -.34), (-.375, -.195, -.358)]),
               ("L", [(-.395, -.035, .11), (-.325, -.032, -.04), (-.455, -.018, -.15), (-.405, .001, -.295),
                      (-.396, .005, -.338), (-.38, .013, -.36)])):
    chain([f"{b}_{s}" for b in ("femur", "tibia", "metatarsus", "pastern_h", "toe_h")], pts, "pelvis")
JOINTS = list(BONES)
bone("h_belly", (-.14, -.06, .02), (-.14, -.06, -.05), "thorax")  # weight-only helpers
bone("h_sternum", (.02, -.02, .03), (.06, -.01, -.02), "thorax")
names = list(BONES)

welded = src.copy()
welded.data = src.data.copy()
bpy.context.collection.objects.link(welded)
bm = bmesh.new()
bm.from_mesh(welded.data)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
bm.to_mesh(welded.data)
bm.free()

arm = bpy.data.armatures.new("camel_rig")
rig = bpy.data.objects.new("camel_rig", arm)
bpy.context.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for name, (head, tail, _) in BONES.items():
    e = arm.edit_bones.new(name)
    e.head, e.tail = head, tail
for name, (head, _, parent) in BONES.items():
    if parent:
        e = arm.edit_bones[name]
        e.parent = arm.edit_bones[parent]
        e.use_connect = (BONES[parent][1] - head).length < 1e-6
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
co = np.array([v.co[:] for v in welded.data.vertices])
ix = names.index
s = np.clip((co[:, 0] + .20) / .15, 0, 1)
s = s * s * (3 - 2 * s)  # the belly follows the abdomen behind the ribs and the rib cage in front
W[:, ix("thorax")] += W[:, ix("h_belly")] * s + W[:, ix("h_sternum")]
W[:, ix("lumbar2")] += W[:, ix("h_belly")] * (1 - s)
W[:, [ix("h_belly"), ix("h_sternum")]] = 0
W /= W.sum(1, keepdims=True)
np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1)
W /= W.sum(1, keepdims=True)
bpy.ops.object.mode_set(mode="EDIT")
for h in ("h_belly", "h_sternum"):
    arm.edit_bones.remove(arm.edit_bones[h])
bpy.ops.object.mode_set(mode="OBJECT")

kd = KDTree(len(co))
for i, c in enumerate(co):
    kd.insert(c, i)
kd.balance()
near = np.array([kd.find(v.co)[1] for v in src.data.vertices])
for name in JOINTS:
    g = src.vertex_groups.new(name=name)
    w = W[near, ix(name)]
    for i in np.where(w > 0)[0]:
        g.add([int(i)], float(w[i]), "REPLACE")
src.parent = rig
src.modifiers.new("Armature", "ARMATURE").object = rig
bpy.data.objects.remove(welded)
bpy.ops.object.select_all(action="DESELECT")
src.select_set(True)
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB", use_selection=True, export_yup=True,
                          export_animations=False, export_skins=True, export_influence_nb=4, export_def_bones=False,
                          export_materials="EXPORT", export_morph=False, export_normals=True, export_texcoords=True)
print(f"wrote {out_glb}: {len(JOINTS)} joints, {len(src.data.vertices)} vertices")

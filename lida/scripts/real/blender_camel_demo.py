"""Render what the rig of scripts/real/blender_camel_rig_prior.py can do, posed by hand (no fitting): chewing (the jaw
opens a little and grinds side to side), a wide yawn with the head up, ears turning on their own, looking around,
the tail swishing and the humps swaying, and two strides of a pace (a camel moves both legs of one side together).
The Limit Rotation constraints in the .blend keep every joint inside its range of motion. Back faces of the body
(the inside of the head shell) render as mouth tissue.

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python scripts/real/blender_camel_demo.py \
      -- data/real_camel_trellis2_prior outputs/real_camel_trellis2_prior/demo
writes <out>/side/####.png and <out>/front/####.png and <out>/segments.json (a third argument, e.g. 10,100,300,
renders only those frames); tests/prior_demo_video.py puts them
into one video with captions. Tested with Blender 5.2 (EEVEE).
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

ARGS = sys.argv[sys.argv.index("--") + 1:]
seq, out = map(Path, ARGS[:2])
ONLY = [int(x) for x in ARGS[2].split(",")] if len(ARGS) > 2 else None  # optional: render only these frames
bpy.ops.wm.open_mainfile(filepath=str(seq / "camel_rig.blend"))
LIM = json.load(open(seq / "joint_limits.json"))["joints"]
sc = bpy.context.scene
rig, body = bpy.data.objects["camel_rig"], bpy.data.objects["geometry_0"]
PB = rig.pose.bones
for p in PB:
    p.rotation_mode = "XYZ"

# inside of the head shell = mouth tissue
nt = body.data.materials[0].node_tree
bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
output = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
# the imported material is fully metallic with its colour scaled by 0.4, which renders nearly black; the fit only uses
# the texture, so for viewing: not metallic, colour as in the texture
bsdf.inputs["Metallic"].default_value = 0.0
texture = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
nt.links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])
geo, tissue, mix = (nt.nodes.new(t) for t in ("ShaderNodeNewGeometry", "ShaderNodeBsdfPrincipled", "ShaderNodeMixShader"))
tissue.inputs["Base Color"].default_value = (0.45, 0.12, 0.13, 1)
nt.links.new(geo.outputs["Backfacing"], mix.inputs[0])
nt.links.new(bsdf.outputs[0], mix.inputs[1])
nt.links.new(tissue.outputs[0], mix.inputs[2])
nt.links.new(mix.outputs[0], output.inputs["Surface"])

for rot, energy in (((50, 0, -60), 3.0), ((60, 0, 120), 1.5), ((-30, 0, 30), 0.8)):
    light = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sc.collection.objects.link(light)
    light.rotation_euler = [math.radians(x) for x in rot]
    light.data.energy = energy
sc.world = bpy.data.worlds.new("world")
sc.world.color = (0.5, 0.5, 0.5)
sc.render.engine = "BLENDER_EEVEE"
sc.render.resolution_x = sc.render.resolution_y = 480
sc.render.film_transparent = True
sc.view_settings.view_transform = "Standard"
CAMS = {}
for name, loc, target, scale in (("side", (0.0, -3.0, 0.05), (0.0, 0.0, 0.0), 1.2),
                                 ("front", (2.4, 1.3, 0.6), (0.06, 0.0, 0.02), 1.25)):
    cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    sc.collection.objects.link(cam)
    cam.data.type, cam.data.ortho_scale = "ORTHO", scale
    cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    CAMS[name] = cam

bones = rig.data.bones
fwd = (bones["humerus_L"].head_local + bones["humerus_R"].head_local - bones["femur_L"].head_local
       - bones["femur_R"].head_local)
fwd.z = 0
fwd.normalize()
UP = Vector((0, 0, 1))
LAT = UP.cross(fwd)  # left
LAT_H = UP.cross((bones["head"].tail_local - bones["head"].head_local).normalized()).normalized()


def about(name, axis, deg):
    """Local Euler of bone `name` for a turn of deg about a rest-pose armature axis."""
    a = (bones[name].matrix_local.to_3x3().transposed() @ Vector(axis)).normalized()
    return Quaternion(a, math.radians(deg)).to_euler("XYZ")


def flex(name, deg):
    """Hinge flexion (positive bends the joint the way it bends) on the hinge axis, local X."""
    return (LIM[name]["flex_sign"] * math.radians(deg), 0.0, 0.0)


def swing(name, deg):
    """Shoulder / hip: positive swings the limb forward (a turn about local X moves the bone's end along local Z)."""
    sgn = 1.0 if bones[name].z_axis.dot(fwd) > 0 else -1.0
    return (sgn * math.radians(deg), 0.0, 0.0)


def env(t, t0, t1):  # 0 -> 1 -> 0 over [t0, t1]
    if not t0 <= t <= t1:
        return 0.0
    return math.sin(math.pi * (t - t0) / (t1 - t0)) ** 2


FPS = 24
SEG = [("chew", 0, 72), ("yawn", 72, 132), ("ears", 132, 180), ("look", 180, 228), ("tail", 228, 276),
       ("pace", 276, 372)]


def pose(f):
    P = {}
    t = f / FPS
    if f < 72:  # chewing cud: open a little, grind side to side
        ph = 2 * math.pi * 1.3 * t
        P["jaw"] = (math.radians(LIM["jaw"]["flex_sign"] * (7 + 6 * math.sin(ph))), 0.0, math.radians(6 * math.cos(ph)))
        P["lower_lip"] = about("lower_lip", LAT_H, 6)
    e = env(f, 72, 132)
    if e:  # yawn / call: head up, mouth wide, lips curl, ears back
        for i in range(2, 8):
            P[f"neck{i}"] = about(f"neck{i}", LAT, -4 * e)
        P["head"] = about("head", LAT_H, -10 * e)
        P["jaw"] = flex("jaw", 35 * e)
        P["lower_lip"] = about("lower_lip", LAT_H, 15 * e)
        for s in "LR":
            P[f"upper_lip_{s}"] = about(f"upper_lip_{s}", LAT_H, -14 * e)
        P["ear_L"], P["ear_R"] = about("ear_L", UP, 40 * e), about("ear_R", UP, -40 * e)
    if 132 <= f < 180:  # each ear turns on its own
        ph = 2 * math.pi * (f - 132) / 48
        P["ear_L"] = about("ear_L", UP, 40 * math.sin(ph))
        P["ear_R"] = about("ear_R", UP, -40 * math.sin(2 * ph))
    e = env(f, 180, 228)
    if e:  # look left, then right
        side = math.sin(2 * math.pi * (f - 180) / 48)
        for i in range(1, 8):
            P[f"neck{i}"] = about(f"neck{i}", UP, 7 * side * e ** 0.5)
        P["head"] = about("head", UP, 15 * side * e ** 0.5)
        P["ear_L"], P["ear_R"] = about("ear_L", UP, -20 * side), about("ear_R", UP, -20 * side)
    if 228 <= f < 276:  # tail swish, humps sway
        ph = 2 * math.pi * (f - 228) / 24
        for i in range(1, 5):
            P[f"tail{i}"] = about(f"tail{i}", fwd, 22 * math.sin(ph - 0.6 * i))
        for h in ("r", "f"):
            P[f"hump_{h}1"] = about(f"hump_{h}1", fwd, 6 * math.sin(ph - 0.5))
            P[f"hump_{h}2"] = about(f"hump_{h}2", fwd, 12 * math.sin(ph - 1.0))
    if f >= 276:  # pace: both legs of a side together, the two sides half a stride apart
        for s, phase in (("L", 0.0), ("R", math.pi)):
            ph = 2 * math.pi * (f - 276) / 48 + phase
            reach, lift = math.sin(ph), max(0.0, math.cos(ph))
            P[f"humerus_{s}"] = swing(f"humerus_{s}", 16 * reach)
            P[f"radius_{s}"] = flex(f"radius_{s}", 20 * lift)
            P[f"metacarpus_{s}"] = flex(f"metacarpus_{s}", 65 * lift)
            P[f"pastern_f_{s}"] = flex(f"pastern_f_{s}", 45 * lift - 10 * (1 - lift))
            P[f"femur_{s}"] = swing(f"femur_{s}", 14 * reach)
            P[f"tibia_{s}"] = flex(f"tibia_{s}", 30 * lift)
            P[f"metatarsus_{s}"] = flex(f"metatarsus_{s}", 40 * lift)
            P[f"pastern_h_{s}"] = flex(f"pastern_h_{s}", 45 * lift - 10 * (1 - lift))
        bob = math.sin(4 * math.pi * (f - 276) / 48)
        P["head"] = about("head", LAT_H, 4 * bob)
        P["neck7"] = about("neck7", LAT, 3 * bob)
        for i in range(1, 5):
            P[f"tail{i}"] = about(f"tail{i}", fwd, 6 * math.sin(2 * math.pi * (f - 276) / 48 - 0.6 * i))
    return P


(out / "side").mkdir(parents=True, exist_ok=True)
(out / "front").mkdir(parents=True, exist_ok=True)
for f in ONLY or range(SEG[-1][2]):
    for p in PB:
        p.rotation_euler = (0, 0, 0)
    for name, rot in pose(f).items():
        PB[name].rotation_euler = rot
    bpy.context.view_layer.update()
    for name, cam in CAMS.items():
        sc.camera = cam
        sc.render.filepath = str(out / name / f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
json.dump({"fps": FPS, "segments": SEG}, open(out / "segments.json", "w"))
print(f"rendered {SEG[-1][2]} frames to {out}")

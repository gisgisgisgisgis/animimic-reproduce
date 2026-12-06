"""Camel rig with motion priors for the TRELLIS.2 camel: joints for what a camel moves, and how far each one may turn.

Built on scripts/real/blender_camel_rig.py (39 joints, same body and legs). Added from camel anatomy and behaviour:
- Mouth. The reconstruction has no mouth opening, so the surface is cut along a mouth line (front of the muzzle, from
  one mouth corner to the other, at 35% of the muzzle height). A jaw hinged at the temporomandibular joint opens it;
  the camel's upper lip is split and each half moves on its own, so it gets a left and a right joint; the lower lip
  hangs from the jaw.
- Ears (swivel, flatten), a neck of 7 joints (camels have 7 long cervical vertebrae), an atlas joint at the back of
  the skull instead of mid-skull, and two joints per hump (fat that sways).
- A range of motion for every joint except the root, written to joint_limits.json (read by run_animamimic.py
  --joint_limits) and set as Limit Rotation constraints in the .blend. Elbow, carpus, stifle and hock are hinges that
  bend one way only, with up to 4 degrees off the hinge; shoulder and hip swing mostly front-back; spine joints turn
  a few degrees; the jaw opens up to 35 degrees with a little side-to-side for chewing.
The shared steps (mouth cut, weights, ranges, mouth interior, export) are in scripts/real/prior_rig.py.

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python scripts/real/blender_camel_rig_prior.py \
      -- data/real_camel_trellis2/input_baked.glb data/real_camel_trellis2_prior
writes <out>/rigged.glb (for run_animamimic.py), <out>/camel_asset.glb (with the mouth interior, for animating),
<out>/joint_limits.json and <out>/camel_rig.blend. Tested with Blender 5.2.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--python") + 1]).resolve().parent))
import prior_rig as pr  # noqa: E402

src_glb, out_dir = sys.argv[sys.argv.index("--") + 1:][:2]
out_dir = Path(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

mesh = pr.Mesh(src_glb)
# Head frame (Blender axes: x forward, y left, z up), from the 39-joint rig's head bone.
H = pr.head_frame([.372, .112, .27], [.485, .19, .295])
S_CORNER = 0.088  # mouth corner, along the head axis


def mouth_height(s):  # 35% up the muzzle, a little lower towards the corners
    return -0.0045 - 0.004 * np.clip((0.15 - s) / 0.06, 0, 1)


pr.cut_mouth(mesh, H, S_CORNER, mouth_height, l_max=0.05)

B = pr.Bones()
ATLAS = H.pt(-0.035, 0, -0.012)  # back of the skull, where the neck enters it
B.chain(["pelvis", "lumbar1", "lumbar2", "thorax", "withers"],
        [(-.36, -.098, .145), (-.26, -.083, .17), (-.185, -.068, .18), (-.11, -.053, .183), (.07, -.015, .165),
         (.165, .008, .095)], None)
B.chain([f"neck{i}" for i in range(1, 8)],  # neck1 = C7 at the withers ... neck7 = C1
        pr.resample([(.165, .008, .095), (.23, .037, .07), (.30, .07, .085), (.345, .095, .14), (.36, .105, .205),
                     ATLAS], 7), "withers")
B.bone("head", ATLAS, H.pt(0.118, 0, 0.018), "neck7")
B.bone("jaw", H.pt(-0.005, 0, -0.018), H.pt(0.125, 0, -0.024), "head")  # temporomandibular joint to chin
B.bone("lower_lip", H.pt(0.125, 0, -0.024), H.pt(0.152, 0, -0.014), "jaw")
for s, sg in (("L", 1), ("R", -1)):
    B.bone(f"upper_lip_{s}", H.pt(0.118, sg * 0.012, 0.008), H.pt(0.152, sg * 0.012, 0.004), "head")
# ears: the farthest points sideways at the back of the skull. The ears are cups, so the straight line from an ear
# tip towards the middle of the head crosses air; the root is the nearest point at least 4/1000 inside the surface.
es, el, eh = H.coords(mesh.wpos)
for s, sg in (("L", 1), ("R", -1)):
    m = (es > -0.08) & (es < -0.015) & (eh > 0.0) & (eh < 0.08) & (sg * el > 0)
    i = np.where(m)[0][np.argmax(sg * el[m])]
    tip = mesh.wpos[i]
    cands = [H.pt(es[i] + ds, sg * (abs(el[i]) - dl), eh[i] + dh) for ds in np.arange(0, 0.035, 0.0025)
             for dl in np.arange(0.005, 0.05, 0.0025) for dh in np.arange(-0.03, 0.005, 0.0025)]
    root = min((c for c in cands if mesh.depth(c) >= 0.004), key=lambda c: np.linalg.norm(np.array(c) - tip))
    B.bone(f"ear_{s}", root, tuple(tip + 0.004 * (np.array(root) - tip) / np.linalg.norm(np.array(root) - tip)), "head")
B.chain(["hump_r1", "hump_r2"], [(-.24, -.088, .24), (-.25, -.09, .30), (-.265, -.097, .365)], "lumbar1")
B.chain(["hump_f1", "hump_f2"], [(0, -.027, .235), (-.003, -.028, .28), (-.01, -.03, .325)], "thorax")
B.chain(["tail1", "tail2", "tail3", "tail4"],
        [(-.43, -.112, .145), (-.459, -.117, .09), (-.469, -.12, .035), (-.475, -.121, -.015), (-.481, -.122, -.085)],
        "pelvis")
FORE = ("scapula", "humerus", "radius", "metacarpus", "pastern_f", "toe_f")
HIND = ("femur", "tibia", "metatarsus", "pastern_h", "toe_h")
for s, pts in (("R", [(.09, -.055, .17), (.165, -.055, .06), (.125, -.058, 0), (.167, -.045, -.19), (.2, -.013, -.3),
                      (.212, -.009, -.325), (.265, .005, -.333)]),
               ("L", [(.07, .02, .17), (.125, .055, .06), (.045, .052, 0), (-.042, .043, -.195), (-.113, .032, -.3),
                      (-.122, .034, -.332), (-.085, .045, -.358)])):
    B.chain([f"{b}_{s}" for b in FORE], pts, "withers")
for s, pts in (("R", [(-.365, -.151, .11), (-.352, -.157, -.035), (-.458, -.155, -.175), (-.440, -.178, -.303),
                      (-.425, -.184, -.34), (-.375, -.195, -.358)]),
               ("L", [(-.395, -.035, .11), (-.325, -.032, -.04), (-.455, -.018, -.15), (-.405, .001, -.295),
                      (-.396, .005, -.338), (-.38, .013, -.36)])):
    B.chain([f"{b}_{s}" for b in HIND], pts, "pelvis")
JOINTS = list(B.d)
B.bone("h_belly", (-.14, -.06, .02), (-.14, -.06, -.05), "thorax")  # weight-only helpers, folded in below
B.bone("h_sternum", (.02, -.02, .03), (.06, -.01, -.02), "thorax")

# ranges of motion
fwd = (np.mean([B.d[f"humerus_{s}"][0] for s in "LR"], 0) - np.mean([B.d[f"femur_{s}"][0] for s in "LR"], 0))
fwd[2] = 0
fwd /= np.linalg.norm(fwd)
LAT = np.cross([0, 0, 1.0], fwd)  # body left-right axis
# hinge: (flexion moves the bone's far end "fwd" / "back" / "down", flexion range from straight in degrees, extension
# allowed past the rest pose, off-axis degrees); None range = symmetric. Flexion ranges allow kneeling (couching).
HINGE = {}
for s in "LR":
    HINGE[f"humerus_{s}"] = ("fwd", None, 50, 12)        # shoulder: swings both ways, a little abduction
    HINGE[f"radius_{s}"] = ("fwd", (15, 135), 30, 4)      # elbow: bends forward only
    HINGE[f"metacarpus_{s}"] = ("back", (-8, 150), 0, 4)  # carpus (the camel's "knee"): bends back only
    HINGE[f"pastern_f_{s}"] = ("back", (-75, 100), 0, 6)  # fetlock: strongly dorsiflexed in stance
    HINGE[f"toe_f_{s}"] = ("back", None, 40, 10)
    HINGE[f"femur_{s}"] = ("fwd", None, 50, 12)           # hip
    HINGE[f"tibia_{s}"] = ("back", (15, 135), 30, 4)      # stifle: bends back only
    HINGE[f"metatarsus_{s}"] = ("fwd", (10, 130), 35, 4)  # hock: bends forward only
    HINGE[f"pastern_h_{s}"] = ("back", (-75, 100), 0, 6)
    HINGE[f"toe_h_{s}"] = ("back", None, 40, 10)
HINGE["jaw"] = ("down", (-2, 35), 0, 8)  # opens 35 degrees; side-to-side for chewing
BALL = {"lumbar1": 8, "lumbar2": 8, "thorax": 5, "withers": 8, "head": 35, "lower_lip": 20, "upper_lip_L": 15,
        "upper_lip_R": 15, "ear_L": 50, "ear_R": 50, "hump_r1": 8, "hump_r2": 15, "hump_f1": 8, "hump_f2": 15,
        "tail1": 25, "tail2": 30, "tail3": 30, "tail4": 30, "scapula_L": 15, "scapula_R": 15,
        **{f"neck{i}": 18 for i in range(1, 8)}}
limits, roll_axis = pr.ranges(B, HINGE, BALL, JOINTS, "pelvis", {"fwd": fwd, "back": -fwd, "down": -H.u},
                              lambda name: H.l if name == "jaw" else LAT)


def fold(W, wco, ix):
    s = np.clip((wco[:, 0] + .20) / .15, 0, 1)
    s = s * s * (3 - 2 * s)  # the belly follows the abdomen behind the ribs and the rib cage in front
    W[:, ix("thorax")] += W[:, ix("h_belly")] * s + W[:, ix("h_sternum")]
    W[:, ix("lumbar2")] += W[:, ix("h_belly")] * (1 - s)


rig = pr.armature_and_weights(mesh, B, roll_axis, JOINTS, "camel_rig", fold, ("h_belly", "h_sternum"))
mouth = pr.mouth_interior(mesh, H, S_CORNER, mouth_height, rig, cap_l=0.06, cap_h=(-0.05, 0.06), band=0.024)
pr.add_constraints(rig, limits)
print("joints outside the surface:", pr.joints_outside(mesh, B, JOINTS))
pr.export(out_dir, mesh, rig, mouth, limits, JOINTS, "scripts/real/blender_camel_rig_prior.py", "camel_asset.glb",
          "camel_rig.blend")

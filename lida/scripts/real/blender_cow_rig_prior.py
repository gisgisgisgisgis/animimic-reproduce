"""Cow rig with motion priors for the DAVIS 2017 "cows" clip (frame-0 mesh data/davis_cows, Hunyuan3D-2). Same steps
as the camel, puppy, wolf and cat (shared code in scripts/real/prior_rig.py).

From cattle anatomy and the clip (a polled cow walks past, swinging its tail; a bell hangs from its collar):
- Mouth cut along a line low on the muzzle, a jaw hinged at the temporomandibular joint (opens up to 30 degrees, with
  some side-to-side for chewing), a lower lip; the throat behind the jaw joint follows the neck; a closed bag is the
  mouth interior (only in the .blend and the asset glb).
- Ears that stick out sideways, one joint each (60 degrees: cattle flick and turn them all the time); a 3-joint neck;
  an atlas joint behind the poll that turns the head up to 35 degrees; a 5-joint tail hanging from the rump; the
  bell on its own joint below the collar, swinging like a pendulum (50 degrees).
- Unguligrade legs as the camel's: elbow and stifle bend one way, carpus only backward, hock only forward, fetlock
  dorsiflexed in stance; up to 4 degrees off each hinge, 12 at shoulder and hip. The udder follows the pelvis, not
  the hind legs; the belly and brisket follow the trunk.
Body frame from the trunk (forward = towards the head; the rump is the highest point, so the direction was set by
hand), head frame from behind the poll to the muzzle. Each leg follows its own cross-sections: in frame 0 the left
fore leg is lifted with its carpus bent and the hind legs are mid-stride.

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python scripts/real/blender_cow_rig_prior.py \
      -- data/davis_cows/input_baked.glb data/davis_cows_prior
writes <out>/rigged.glb, <out>/cow_asset.glb, <out>/joint_limits.json and <out>/cow_rig.blend. Tested with Blender 5.2.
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
D = pr.Frame([0.043, -0.00585, 0.0], [0.9817, 0.1904, 0.0], [-0.1904, 0.9817, 0.0], [0.0, 0.0, 1.0])  # body
H = pr.head_frame([0.3081, 0.0456, 0.17], [0.4924, 0.0406, 0.05])  # behind the poll -> muzzle
S_CORNER = 0.14


def mouth_height(s):  # low on the muzzle, a third of the way up from the chin
    return np.full_like(np.asarray(s, float), -0.035)


pr.cut_mouth(mesh, H, S_CORNER, mouth_height, l_max=0.10)  # wider than the muzzle: only the line itself is cut

B = pr.Bones()
P, Q = D.pt, H.pt
ATLAS = Q(0, 0, 0)
B.chain(["pelvis", "lumbar1", "lumbar2", "thorax", "withers"],
        [P(-.44, .01, .16), P(-.32, .01, .17), P(-.20, .01, .18), P(-.08, .01, .18), P(.04, .01, .18), P(.12, .01, .17)],
        None)
B.chain(["neck1", "neck2", "neck3"], pr.resample([P(.12, .01, .17), P(.20, .01, .17), ATLAS], 3), "withers")
B.bone("head", ATLAS, Q(.17, 0, 0), "neck3")
B.bone("jaw", Q(.05, 0, -.045), Q(.195, 0, -.05), "head")  # temporomandibular joint to chin
B.bone("lower_lip", Q(.195, 0, -.05), Q(.222, 0, -.042), "jaw")
# ears stick out sideways: the tip is the most lateral point; the root at least 8/1000 inside, 6-12 cm towards the
# middle of the head, as close to the tip as that allows
es, el, eh = H.coords(mesh.wpos)
for s, sg in (("L", 1), ("R", -1)):
    m = (es > -0.03) & (es < 0.08) & (sg * el > 0.08) & (eh > -0.05) & (eh < 0.06)
    i = np.where(m)[0][np.argmax(sg * el[m])]
    tip = mesh.wpos[i]
    cands = [Q(es[i] + ds, el[i] - sg * dl, eh[i] + dh) for ds in np.arange(-0.03, 0.035, 0.005)
             for dl in np.arange(0.06, 0.125, 0.005) for dh in np.arange(-0.03, 0.035, 0.005)]
    root = min((c for c in cands if mesh.depth(c) >= 0.008), key=lambda c: np.linalg.norm(np.array(c) - tip))
    B.bone(f"ear_{s}", root, tuple(tip + 0.004 * (np.array(root) - tip) / np.linalg.norm(np.array(root) - tip)), "head")
B.bone("bell", P(.255, -.01, .06), P(.26, -.015, -.035), "neck3")  # from the throat through the strap to the bell
B.chain([f"tail{i}" for i in range(1, 6)],
        [P(-.50, -.012, .20), P(-.522, -.013, .14), P(-.524, -.015, .06), P(-.522, -.018, -.02), P(-.528, -.018, -.09),
         P(-.534, -.022, -.165)], "pelvis")
LEGS_F = {"R": [P(.02, -.05, .21), P(.12, -.07, .07), P(.03, -.05, -.06), P(.031, -.03, -.15), P(.032, -.026, -.25),
                P(.072, -.032, -.288)],
          "L": [P(.0, .06, .21), P(.09, .08, .07), P(-.025, .065, -.06), P(-.033, .04, -.172), P(-.093, .002, -.228),
                P(-.116, -.006, -.262)]}
LEGS_H = {"R": [P(-.44, -.07, .12), P(-.405, -.068, 0), P(-.49, -.055, -.12), P(-.484, -.053, -.25),
                P(-.455, -.053, -.288)],
          "L": [P(-.44, .08, .12), P(-.385, .045, -.01), P(-.418, .026, -.11), P(-.357, 0, -.25), P(-.32, 0, -.288)]}
for s in ("L", "R"):
    B.chain([f"{b}_{s}" for b in ("scapula", "humerus", "radius", "metacarpus", "pastern_f")], LEGS_F[s], "withers")
for s in ("L", "R"):
    B.chain([f"{b}_{s}" for b in ("femur", "tibia", "metatarsus", "pastern_h")], LEGS_H[s], "pelvis")
JOINTS = list(B.d)
B.bone("h_belly", P(-.18, .01, 0), P(-.18, .01, -.06), "thorax")  # weight-only helpers, folded in below
B.bone("h_sternum", P(.06, .01, .0), P(.08, .01, -.05), "thorax")
B.bone("h_udder", P(-.36, .01, .03), P(-.37, .01, -.03), "pelvis")

HINGE = {}
for s in "LR":
    HINGE[f"humerus_{s}"] = ("fwd", None, 45, 12)        # shoulder: swings both ways, a little abduction
    HINGE[f"radius_{s}"] = ("fwd", (15, 135), 30, 4)      # elbow: bends forward only
    HINGE[f"metacarpus_{s}"] = ("back", (-8, 150), 0, 4)  # carpus ("knee"): bends back only
    HINGE[f"pastern_f_{s}"] = ("back", (-75, 100), 0, 6)  # fetlock: dorsiflexed in stance
    HINGE[f"femur_{s}"] = ("fwd", None, 45, 12)           # hip
    HINGE[f"tibia_{s}"] = ("back", (15, 135), 30, 4)      # stifle: bends back only
    HINGE[f"metatarsus_{s}"] = ("fwd", (10, 130), 35, 4)  # hock: bends forward only
    HINGE[f"pastern_h_{s}"] = ("back", (-75, 100), 0, 6)
HINGE["jaw"] = ("down", (-2, 30), 0, 8)  # opens 30 degrees; side-to-side for chewing
BALL = {"lumbar1": 8, "lumbar2": 8, "thorax": 5, "withers": 8, "head": 35, "lower_lip": 15, "scapula_L": 18,
        "scapula_R": 18, "ear_L": 60, "ear_R": 60, "bell": 50, **{f"neck{i}": 25 for i in range(1, 4)},
        "tail1": 30, **{f"tail{i}": 40 for i in range(2, 6)}}
limits, roll_axis = pr.ranges(B, HINGE, BALL, JOINTS, "pelvis", {"fwd": D.f, "back": -D.f, "down": -H.u},
                              lambda name: H.l if name == "jaw" else D.l)


def fold(W, wco, ix):
    bs, _, _ = D.coords(wco)
    s = np.clip((bs + .14) / .15, 0, 1)
    s = s * s * (3 - 2 * s)  # the belly follows the abdomen behind the ribs and the rib cage in front
    W[:, ix("thorax")] += W[:, ix("h_belly")] * s + W[:, ix("h_sternum")]
    W[:, ix("lumbar2")] += W[:, ix("h_belly")] * (1 - s)
    W[:, ix("pelvis")] += W[:, ix("h_udder")]  # the udder hangs from the pelvis, it does not swing with the legs
    hs, _, _ = H.coords(wco)  # throat behind the jaw joint follows the neck
    keep = np.clip((hs - .04) / .05, 0, 1)
    keep = keep * keep * (3 - 2 * keep)
    W[:, ix("neck3")] += W[:, ix("jaw")] * (1 - keep)
    W[:, ix("jaw")] *= keep


rig = pr.armature_and_weights(mesh, B, roll_axis, JOINTS, "cow_rig", fold, ("h_belly", "h_sternum", "h_udder"))
mouth = pr.mouth_bag(mesh, H, (0.17, 0.0, -0.03), (0.04, 0.035, 0.022), mouth_height, rig, band=0.025)
pr.add_constraints(rig, limits)
print("joints outside the surface:", pr.joints_outside(mesh, B, JOINTS))
pr.export(out_dir, mesh, rig, mouth, limits, JOINTS, "scripts/real/blender_cow_rig_prior.py", "cow_asset.glb",
          "cow_rig.blend")

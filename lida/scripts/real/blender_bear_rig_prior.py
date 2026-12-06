"""Brown bear rig with motion priors for the DAVIS 2017 "bear" clip (frame-0 mesh data/davis_bear, Hunyuan3D-2). Same
steps as the camel, puppy, wolf, cat and cow (shared code in scripts/real/prior_rig.py).

From bear anatomy and the clip (a brown bear walks over rocks with its head held low):
- Mouth cut along the lip line on the snout, a jaw hinged at the temporomandibular joint that opens wide (50 degrees),
  mobile lips (a lower lip and left and right upper lips); the throat behind the jaw joint follows the neck; a closed
  bag is the mouth interior (only in the .blend and the asset glb).
- Small round ears, one joint each (40 degrees); a long 4-joint neck; an atlas joint that turns the head up to 40
  degrees; a flexible spine under the shoulder hump. The stub tail is hidden in the fur and gets no joint.
- Plantigrade legs: the whole sole of the hind foot and the palm of the fore paw reach the ground, so the hind foot
  hinges at the ankle (heel) and the fore paw at the wrist, both with wide ranges; elbow and knee bend one way; bears
  rotate the forearm and swing the shoulder far more than hoofed animals, so the off-axis allowance is larger
  (8 degrees at elbow and wrist, 20 at the shoulder, 15 at the hip).
Body frame from the trunk (forward = towards the head; the shoulder hump and rump are as high as the head, so the
direction was set by hand), head frame from the back of the skull to the nose. Each leg follows its own
cross-sections: in frame 0 the right fore paw reaches forward, the left fore paw is under the chest, the left hind foot
is pushing off at the back and the right hind foot is lifted.

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python scripts/real/blender_bear_rig_prior.py \
      -- data/davis_bear/input_baked.glb data/davis_bear_prior
writes <out>/rigged.glb, <out>/bear_asset.glb, <out>/joint_limits.json and <out>/bear_rig.blend. Tested with Blender 5.2.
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
D = pr.Frame([-0.0293, -0.0399, 0.0], [-0.9859, 0.1674, 0.0], [-0.1674, -0.9859, 0.0], [0.0, 0.0, 1.0])  # body
H = pr.head_frame([-0.3496, 0.0449, 0.12], [-0.4975, 0.07, 0.0])  # back of the skull -> nose
S_CORNER = 0.10


def mouth_height(s):  # the lip line, rising a little towards the front of the snout
    return -0.05 + 0.1 * (np.asarray(s, float) - 0.10)


pr.cut_mouth(mesh, H, S_CORNER, mouth_height, l_max=0.10)

B = pr.Bones()
P, Q = D.pt, H.pt
ATLAS = Q(0, 0, 0)
B.chain(["pelvis", "lumbar1", "lumbar2", "thorax", "withers"],
        [P(-.40, -.05, .05), P(-.28, -.055, .12), P(-.16, -.055, .15), P(-.04, -.05, .16), P(.08, -.045, .16),
         P(.18, -.045, .15)], None)
B.chain([f"neck{i}" for i in range(1, 5)], pr.resample([P(.18, -.045, .15), P(.27, -.035, .14), ATLAS], 4), "withers")
B.bone("head", ATLAS, Q(.18, 0, -.01), "neck4")
B.bone("jaw", Q(.05, 0, -.055), Q(.17, 0, -.06), "head")  # temporomandibular joint to chin
B.bone("lower_lip", Q(.17, 0, -.06), Q(.19, 0, -.05), "jaw")
for s, sg in (("L", 1), ("R", -1)):
    B.bone(f"upper_lip_{s}", Q(.13, sg * .03, -.035), Q(.185, sg * .018, -.035), "head")
# ears: the highest point on each side of the head; the root at least 6/1000 inside the surface, near the tip
es, el, eh = H.coords(mesh.wpos)
for s, sg in (("L", 1), ("R", -1)):
    m = (es > -0.08) & (es < 0.06) & (eh > 0.06) & (sg * el > 0.04)
    i = np.where(m)[0][np.argmax(eh[m])]
    tip = mesh.wpos[i]
    cands = [Q(es[i] + ds, el[i] - sg * dl, eh[i] - dh) for ds in np.arange(-0.03, 0.035, 0.005)
             for dl in np.arange(0.0, 0.055, 0.005) for dh in np.arange(0.03, 0.085, 0.005)]
    root = min((c for c in cands if mesh.depth(c) >= 0.006), key=lambda c: np.linalg.norm(np.array(c) - tip))
    B.bone(f"ear_{s}", root, tuple(tip + 0.004 * (np.array(root) - tip) / np.linalg.norm(np.array(root) - tip)), "head")
LEGS_F = {"L": [P(-.02, 0, .22), P(.10, .03, .06), P(.05, .03, -.075), P(.028, -.01, -.215), P(.09, -.014, -.245),
                P(.125, -.014, -.26)],
          "R": [P(.04, -.08, .22), P(.17, -.10, .06), P(.165, -.10, -.08), P(.18, -.07, -.19), P(.27, -.035, -.245),
                P(.32, -.03, -.268)]}
LEGS_H = {"L": [P(-.39, .01, .04), P(-.375, .01, -.085), P(-.465, 0, -.185), P(-.50, -.005, -.235),
                P(-.49, 0, -.27)],
          "R": [P(-.38, -.11, .04), P(-.29, -.135, -.075), P(-.285, -.10, -.20), P(-.22, -.09, -.245),
                P(-.19, -.09, -.262)]}
for s in ("L", "R"):
    B.chain([f"{b}_{s}" for b in ("scapula", "humerus", "radius", "metacarpus", "paw_f")], LEGS_F[s], "withers")
for s in ("L", "R"):
    B.chain([f"{b}_{s}" for b in ("femur", "tibia", "metatarsus", "paw_h")], LEGS_H[s], "pelvis")
JOINTS = list(B.d)
B.bone("h_belly", P(-.18, -.05, 0), P(-.18, -.05, -.06), "thorax")  # weight-only helpers, folded in below
B.bone("h_sternum", P(.10, -.05, 0), P(.12, -.05, -.06), "thorax")

HINGE = {}
for s in "LR":
    HINGE[f"humerus_{s}"] = ("fwd", None, 55, 20)         # shoulder: wide swing and rotation
    HINGE[f"radius_{s}"] = ("fwd", (10, 140), 30, 8)      # elbow: bends forward; the forearm also rotates a little
    HINGE[f"metacarpus_{s}"] = ("back", (-100, 60), 0, 8)  # wrist: the palm is flat in stance, folds back in swing
    HINGE[f"paw_f_{s}"] = ("back", None, 30, 10)           # digits
    HINGE[f"femur_{s}"] = ("fwd", None, 50, 15)           # hip
    HINGE[f"tibia_{s}"] = ("back", (10, 140), 30, 6)      # knee: bends back only
    HINGE[f"metatarsus_{s}"] = ("fwd", (25, 115), 0, 8)   # ankle: the sole lies flat in stance, the heel lifts at push-off
    HINGE[f"paw_h_{s}"] = ("back", None, 30, 10)           # toes
HINGE["jaw"] = ("down", (-2, 50), 0, 6)  # bears open their mouths wide
BALL = {"lumbar1": 12, "lumbar2": 12, "thorax": 6, "withers": 10, "head": 40, "lower_lip": 15, "upper_lip_L": 15,
        "upper_lip_R": 15, "scapula_L": 25, "scapula_R": 25, "ear_L": 40, "ear_R": 40,
        **{f"neck{i}": 25 for i in range(1, 5)}}
limits, roll_axis = pr.ranges(B, HINGE, BALL, JOINTS, "pelvis", {"fwd": D.f, "back": -D.f, "down": -H.u},
                              lambda name: H.l if name == "jaw" else D.l)


def fold(W, wco, ix):
    bs, _, _ = D.coords(wco)
    s = np.clip((bs + .14) / .15, 0, 1)
    s = s * s * (3 - 2 * s)  # the belly follows the abdomen behind the ribs and the rib cage in front
    W[:, ix("thorax")] += W[:, ix("h_belly")] * s + W[:, ix("h_sternum")]
    W[:, ix("lumbar2")] += W[:, ix("h_belly")] * (1 - s)
    hs, _, _ = H.coords(wco)  # throat behind the jaw joint follows the neck
    keep = np.clip((hs - .03) / .05, 0, 1)
    keep = keep * keep * (3 - 2 * keep)
    W[:, ix("neck4")] += W[:, ix("jaw")] * (1 - keep)
    W[:, ix("jaw")] *= keep


rig = pr.armature_and_weights(mesh, B, roll_axis, JOINTS, "bear_rig", fold, ("h_belly", "h_sternum"))
mouth = pr.mouth_bag(mesh, H, (0.145, 0.0, -0.05), (0.035, 0.03, 0.018), mouth_height, rig, band=0.02)
pr.add_constraints(rig, limits)
print("joints outside the surface:", pr.joints_outside(mesh, B, JOINTS))
pr.export(out_dir, mesh, rig, mouth, limits, JOINTS, "scripts/real/blender_bear_rig_prior.py", "bear_asset.glb",
          "bear_rig.blend")

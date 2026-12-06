"""Cat rig with motion priors for the paper's tabby kitten (ref_2, frame-0 mesh data/paper_cat). Same steps as the camel,
puppy and wolf (shared code in scripts/real/prior_rig.py).

From cat anatomy and the clip (the kitten looks around a lot, its raised tail curls, its ears turn):
- Mouth cut along the faint crease under the nose (a cat's muzzle is short), a jaw hinged at the temporomandibular
  joint (opens up to 40 degrees: meowing, yawning), whisker pads as upper lips and a lower lip; the throat behind the
  jaw joint follows the neck; a closed bag is the mouth interior. The collar is part of the mesh and follows the neck.
- Very mobile ears with one joint each (70 degrees), a 4-joint neck under the collar, an atlas joint that turns the
  head up to 45 degrees, a 6-joint tail along its raised curl (40 degrees each), a flexible spine (lumbar 15).
- Digitigrade legs as the dog's: elbow and stifle bend one way, carpus a little hyperextended in stance, hock bends
  forward; up to 5 degrees off each hinge, 15 at shoulder and hip.
Body frame from the trunk (forward = towards the head; the tail tip is higher than the head, so the direction was
checked by eye), head frame from the back of the skull to the nose tip. The hind legs are not left-right symmetric
in this mesh; each leg follows its own cross-sections.

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python scripts/real/blender_cat_rig_prior.py \
      -- data/paper_cat/input_baked.glb data/paper_cat_prior
writes <out>/rigged.glb, <out>/cat_asset.glb, <out>/joint_limits.json and <out>/cat_rig.blend. Tested with Blender 5.2.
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
D = pr.Frame([0.0534, -0.0416, 0.0], [0.7341, -0.679, 0.0], [0.679, 0.7341, 0.0], [0.0, 0.0, 1.0])  # body
H = pr.head_frame([0.1709, -0.1502, 0.2], [0.3651, -0.3379, 0.2233])  # back of the skull -> nose tip
S_CORNER = 0.195


def mouth_height(s):  # the crease under the nose
    return np.full_like(np.asarray(s, float), -0.028)


pr.cut_mouth(mesh, H, S_CORNER, mouth_height, l_max=0.055, line_tol=0.006)  # the cat's face is wide: cut the line only

B = pr.Bones()
P, Q = D.pt, H.pt
ATLAS = Q(0, 0, 0)
B.chain(["pelvis", "lumbar1", "lumbar2", "thorax", "withers"],
        [P(-.40, 0, 0), P(-.30, 0, .02), P(-.18, 0, .03), P(-.06, 0, .03), P(.06, 0, .03), P(.10, 0, .06)], None)
B.chain([f"neck{i}" for i in range(1, 5)], pr.resample([P(.10, 0, .06), P(.13, 0, .13), ATLAS], 4), "withers")
B.bone("head", ATLAS, Q(.22, 0, .02), "neck4")
B.bone("jaw", Q(.08, 0, -.06), Q(.225, 0, -.06), "head")  # temporomandibular joint to chin
B.bone("lower_lip", Q(.225, 0, -.06), Q(.245, 0, -.045), "jaw")
for s, sg in (("L", 1), ("R", -1)):
    B.bone(f"upper_lip_{s}", Q(.20, sg * .035, -.015), Q(.25, sg * .025, -.02), "head")
# ears: the highest point on each side of the head; the root at least 6/1000 inside the surface, near the tip
es, el, eh = H.coords(mesh.wpos)
for s, sg in (("L", 1), ("R", -1)):
    m = (es > -0.05) & (es < 0.15) & (eh > 0.15) & (sg * el > 0)
    i = np.where(m)[0][np.argmax(eh[m])]
    tip = mesh.wpos[i]
    cands = [Q(es[i] + ds, el[i] - sg * dl, eh[i] - dh) for ds in np.arange(-0.03, 0.035, 0.005)
             for dl in np.arange(0.0, 0.07, 0.005) for dh in np.arange(0.05, 0.13, 0.005)]
    root = min((c for c in cands if mesh.depth(c) >= 0.006), key=lambda c: np.linalg.norm(np.array(c) - tip))
    B.bone(f"ear_{s}", root, tuple(tip + 0.004 * (np.array(root) - tip) / np.linalg.norm(np.array(root) - tip)), "head")
B.chain([f"tail{i}" for i in range(1, 7)],
        [P(-.41, 0, .07), P(-.48, 0, .14), P(-.53, 0, .20), P(-.566, 0, .26), P(-.572, 0, .33), P(-.545, 0, .40),
         P(-.48, .012, .465)], "pelvis")
LEGS_F = {"L": [P(.02, .06, 0), P(.10, .09, -.10), P(.07, .105, -.21), P(.12, .11, -.415), P(.15, .11, -.46),
                P(.20, .11, -.49)],
          "R": [P(.02, -.06, 0), P(.10, -.09, -.10), P(.07, -.105, -.21), P(.12, -.11, -.415), P(.15, -.11, -.46),
                P(.20, -.11, -.49)]}
LEGS_H = {"L": [P(-.37, .10, -.02), P(-.27, .13, -.16), P(-.367, .142, -.34), P(-.335, .142, -.44), P(-.28, .143, -.49)],
          "R": [P(-.38, -.06, -.02), P(-.29, -.075, -.16), P(-.397, -.083, -.34), P(-.36, -.082, -.44),
                P(-.31, -.081, -.49)]}
for s in ("L", "R"):
    B.chain([f"{b}_{s}" for b in ("scapula", "humerus", "radius", "metacarpus", "paw_f")], LEGS_F[s], "withers")
for s in ("L", "R"):
    B.chain([f"{b}_{s}" for b in ("femur", "tibia", "metatarsus", "paw_h")], LEGS_H[s], "pelvis")
JOINTS = list(B.d)
B.bone("h_belly", P(-.18, 0, -.10), P(-.18, 0, -.18), "thorax")  # weight-only helpers, folded in below
B.bone("h_sternum", P(.05, 0, -.10), P(.08, 0, -.16), "thorax")

HINGE = {}
for s in "LR":
    HINGE[f"humerus_{s}"] = ("fwd", None, 55, 15)
    HINGE[f"radius_{s}"] = ("fwd", (15, 140), 30, 5)
    HINGE[f"metacarpus_{s}"] = ("back", (-15, 150), 0, 5)
    HINGE[f"paw_f_{s}"] = ("back", None, 45, 10)
    HINGE[f"femur_{s}"] = ("fwd", None, 55, 15)
    HINGE[f"tibia_{s}"] = ("back", (15, 140), 30, 5)
    HINGE[f"metatarsus_{s}"] = ("fwd", (10, 140), 35, 5)
    HINGE[f"paw_h_{s}"] = ("back", None, 45, 10)
HINGE["jaw"] = ("down", (-2, 40), 0, 5)
BALL = {"lumbar1": 15, "lumbar2": 15, "thorax": 8, "withers": 10, "head": 45, "lower_lip": 12, "upper_lip_L": 12,
        "upper_lip_R": 12, "scapula_L": 20, "scapula_R": 20, "ear_L": 70, "ear_R": 70,
        **{f"neck{i}": 25 for i in range(1, 5)}, **{f"tail{i}": 40 for i in range(1, 7)}}
limits, roll_axis = pr.ranges(B, HINGE, BALL, JOINTS, "pelvis", {"fwd": D.f, "back": -D.f, "down": -H.u},
                              lambda name: H.l if name == "jaw" else D.l)


def fold(W, wco, ix):
    bs, _, _ = D.coords(wco)
    s = np.clip((bs + .14) / .15, 0, 1)
    s = s * s * (3 - 2 * s)  # the belly follows the abdomen behind the ribs and the rib cage in front
    W[:, ix("thorax")] += W[:, ix("h_belly")] * s + W[:, ix("h_sternum")]
    W[:, ix("lumbar2")] += W[:, ix("h_belly")] * (1 - s)
    hs, _, _ = H.coords(wco)  # throat behind the jaw joint follows the neck
    keep = np.clip((hs - .06) / .05, 0, 1)
    keep = keep * keep * (3 - 2 * keep)
    W[:, ix("neck4")] += W[:, ix("jaw")] * (1 - keep)
    W[:, ix("jaw")] *= keep


rig = pr.armature_and_weights(mesh, B, roll_axis, JOINTS, "cat_rig", fold, ("h_belly", "h_sternum"))
mouth = pr.mouth_bag(mesh, H, (0.215, 0.0, -0.035), (0.03, 0.035, 0.025), mouth_height, rig, band=0.02)
pr.add_constraints(rig, limits)
print("joints outside the surface:", pr.joints_outside(mesh, B, JOINTS))
pr.export(out_dir, mesh, rig, mouth, limits, JOINTS, "scripts/real/blender_cat_rig_prior.py", "cat_asset.glb",
          "cat_rig.blend")

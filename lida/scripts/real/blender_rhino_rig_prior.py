"""White rhinoceros rig with motion priors for the DAVIS 2017 "rhino" clip (frame-0 mesh data/davis_rhino,
Hunyuan3D-2). Same steps as the camel, puppy, wolf, cat, cow and bear (shared code in scripts/real/prior_rig.py).

From rhinoceros anatomy and the clip (a white rhino walks past with its big head held low):
- The mouth is low at the front of the square muzzle: the surface is cut along a line there, a jaw hinged at the
  temporomandibular joint opens it (30 degrees), the broad upper lip that crops grass gets its own joint and the lower
  lip hangs from the jaw; the throat behind the jaw joint follows the neck; a closed bag is the mouth interior (only
  in the .blend and the asset glb). Both horns are part of the skull and get no joint.
- Tubular ears that swivel independently, one joint each (60 degrees); a short thick 3-joint neck; an atlas joint that
  turns the heavy head up to 30 degrees; a stiff spine; a thin 3-joint tail hanging from the rump.
- Heavy, nearly columnar legs: elbow and stifle bend one way, carpus only backward, hock only forward, smaller ranges
  than a cow's and up to 4 degrees off each hinge (10 at shoulder and hip); three toes on a pad at the end.
Body frame from the trunk (forward = towards the head), head frame from the back of the skull to the front of the
upper lip. Each leg follows its own cross-sections.

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python scripts/real/blender_rhino_rig_prior.py \
      -- data/davis_rhino/input_baked.glb data/davis_rhino_prior
writes <out>/rigged.glb, <out>/rhino_asset.glb, <out>/joint_limits.json and <out>/rhino_rig.blend. Tested with Blender 5.2.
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
D = pr.Frame([0.0192, 0.0122, 0.0], [-0.968, 0.2509, 0.0], [-0.2509, -0.968, 0.0], [0.0, 0.0, 1.0])  # body
H = pr.head_frame([-0.2615, 0.0850, 0.08], [-0.4938, 0.1452, -0.06])  # back of the skull -> upper lip
S_CORNER = 0.14


def mouth_height(s):  # low on the front of the muzzle
    return np.full_like(np.asarray(s, float), -0.098)  # -0.10 flips two faces when the cut is snapped onto it


pr.cut_mouth(mesh, H, S_CORNER, mouth_height, l_max=0.10)

B = pr.Bones()
P, Q = D.pt, H.pt
ATLAS = Q(0, 0, 0)
B.chain(["pelvis", "lumbar1", "lumbar2", "thorax", "withers"],
        [P(-.38, 0, .05), P(-.27, 0, .10), P(-.15, 0, .12), P(-.03, 0, .12), P(.09, 0, .13), P(.18, 0, .13)], None)
B.chain(["neck1", "neck2", "neck3"], pr.resample([P(.18, 0, .13), P(.24, 0, .11), ATLAS], 3), "withers")
B.bone("head", ATLAS, Q(.22, 0, -.03), "neck3")
B.bone("jaw", Q(.05, 0, -.09), Q(.225, 0, -.115), "head")  # temporomandibular joint to chin
B.bone("lower_lip", Q(.225, 0, -.115), Q(.255, 0, -.108), "jaw")
B.bone("upper_lip", Q(.20, 0, -.07), Q(.26, 0, -.08), "head")
# ears: the highest point on each side of the skull; the root at least 6/1000 inside the surface, near the tip
es, el, eh = H.coords(mesh.wpos)
for s, sg in (("L", 1), ("R", -1)):
    m = (es > -0.05) & (es < 0.06) & (eh > 0.05) & (sg * el > 0.03)
    i = np.where(m)[0][np.argmax(eh[m])]
    tip = mesh.wpos[i]
    cands = [Q(es[i] + ds, el[i] - sg * dl, eh[i] - dh) for ds in np.arange(-0.03, 0.035, 0.005)
             for dl in np.arange(0.0, 0.065, 0.005) for dh in np.arange(0.03, 0.095, 0.005)]
    root = min((c for c in cands if mesh.depth(c) >= 0.006), key=lambda c: np.linalg.norm(np.array(c) - tip))
    B.bone(f"ear_{s}", root, tuple(tip + 0.004 * (np.array(root) - tip) / np.linalg.norm(np.array(root) - tip)), "head")
B.chain(["tail1", "tail2", "tail3"],
        [P(-.44, .02, .06), P(-.458, .022, .005), P(-.46, .03, -.035), P(-.468, .05, -.062)], "pelvis")
LEGS_F = {"R": [P(.10, -.05, .19), P(.13, -.09, .02), P(.02, -.065, -.10), P(-.01, -.053, -.175), P(-.022, -.045, -.215),
                P(0, -.044, -.25)],
          "L": [P(.10, .05, .19), P(.17, .09, .02), P(.09, .07, -.11), P(.137, .052, -.17), P(.148, .05, -.215),
                P(.165, .042, -.25)]}
LEGS_H = {"R": [P(-.37, -.07, .05), P(-.36, -.065, -.06), P(-.445, -.03, -.16), P(-.451, -.014, -.205),
                P(-.435, -.026, -.245)],
          "L": [P(-.37, .07, .05), P(-.33, .085, -.06), P(-.355, .075, -.155), P(-.335, .055, -.21), P(-.29, .05, -.245)]}
for s in ("L", "R"):
    B.chain([f"{b}_{s}" for b in ("scapula", "humerus", "radius", "metacarpus", "paw_f")], LEGS_F[s], "withers")
for s in ("L", "R"):
    B.chain([f"{b}_{s}" for b in ("femur", "tibia", "metatarsus", "paw_h")], LEGS_H[s], "pelvis")
JOINTS = list(B.d)
B.bone("h_belly", P(-.15, 0, -.02), P(-.15, 0, -.08), "thorax")  # weight-only helpers, folded in below
B.bone("h_sternum", P(.12, 0, -.02), P(.14, 0, -.08), "thorax")

HINGE = {}
for s in "LR":
    HINGE[f"humerus_{s}"] = ("fwd", None, 40, 10)        # shoulder
    HINGE[f"radius_{s}"] = ("fwd", (10, 120), 25, 4)      # elbow: bends forward only
    HINGE[f"metacarpus_{s}"] = ("back", (-10, 120), 0, 4)  # carpus: bends back only
    HINGE[f"paw_f_{s}"] = ("back", None, 25, 6)            # toes on their pad
    HINGE[f"femur_{s}"] = ("fwd", None, 40, 10)           # hip
    HINGE[f"tibia_{s}"] = ("back", (10, 120), 25, 4)      # stifle: bends back only
    HINGE[f"metatarsus_{s}"] = ("fwd", (10, 110), 30, 4)  # hock: bends forward only
    HINGE[f"paw_h_{s}"] = ("back", None, 25, 6)
HINGE["jaw"] = ("down", (-2, 30), 0, 6)
BALL = {"lumbar1": 6, "lumbar2": 6, "thorax": 4, "withers": 6, "head": 30, "lower_lip": 12, "upper_lip": 20,
        "scapula_L": 15, "scapula_R": 15, "ear_L": 60, "ear_R": 60, **{f"neck{i}": 20 for i in range(1, 4)},
        "tail1": 30, "tail2": 40, "tail3": 40}
limits, roll_axis = pr.ranges(B, HINGE, BALL, JOINTS, "pelvis", {"fwd": D.f, "back": -D.f, "down": -H.u},
                              lambda name: H.l if name == "jaw" else D.l)


def fold(W, wco, ix):
    bs, _, _ = D.coords(wco)
    s = np.clip((bs + .12) / .15, 0, 1)
    s = s * s * (3 - 2 * s)  # the belly follows the abdomen behind the ribs and the rib cage in front
    W[:, ix("thorax")] += W[:, ix("h_belly")] * s + W[:, ix("h_sternum")]
    W[:, ix("lumbar2")] += W[:, ix("h_belly")] * (1 - s)
    hs, _, _ = H.coords(wco)  # throat behind the jaw joint follows the neck
    keep = np.clip((hs - .03) / .05, 0, 1)
    keep = keep * keep * (3 - 2 * keep)
    W[:, ix("neck3")] += W[:, ix("jaw")] * (1 - keep)
    W[:, ix("jaw")] *= keep


rig = pr.armature_and_weights(mesh, B, roll_axis, JOINTS, "rhino_rig", fold, ("h_belly", "h_sternum"))
mouth = pr.mouth_bag(mesh, H, (0.20, 0.0, -0.10), (0.04, 0.035, 0.014), mouth_height, rig, band=0.02)
pr.add_constraints(rig, limits)
print("joints outside the surface:", pr.joints_outside(mesh, B, JOINTS))
pr.export(out_dir, mesh, rig, mouth, limits, JOINTS, "scripts/real/blender_rhino_rig_prior.py", "rhino_asset.glb",
          "rhino_rig.blend")

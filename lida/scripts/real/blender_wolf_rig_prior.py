"""Wolf rig with motion priors for the paper's white wolf (ref_5, frame-0 mesh data/paper_wolf). Same steps as the camel
and the puppy (shared code in scripts/real/prior_rig.py), with canine ranges of motion like the puppy's.

From wolf anatomy and the clip (it stands, turns its head towards the camera and back, its bushy tail swings):
- Mouth cut along the crease on the muzzle, a jaw hinged at the temporomandibular joint (opens up to 45 degrees),
  upper lips and a lower lip; the throat behind the jaw joint follows the neck; a closed bag is the mouth interior.
- Upright ears with one joint each (swivel and flatten), a 4-joint neck under the thick ruff, an atlas joint below
  the ears that turns the head up to 40 degrees, a 5-joint tail that hangs down from the rump.
- Digitigrade legs as the puppy's: elbow and stifle bend one way, carpus a little hyperextended in stance, hock bends
  forward; up to 5 degrees off each hinge, 15 at shoulder and hip.
The head is turned about 25 degrees to the left in this mesh, so the mouth, jaw and ears use a head frame (back of the
skull -> nose tip); the body and legs use a body frame (trunk axis). Each leg's joints follow that leg's own
cross-sections; the mesh is not left-right symmetric.

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python scripts/real/blender_wolf_rig_prior.py \
      -- data/paper_wolf/input_baked.glb data/paper_wolf_prior
writes <out>/rigged.glb, <out>/wolf_asset.glb, <out>/joint_limits.json and <out>/wolf_rig.blend. Tested with Blender 5.2.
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
D = pr.Frame([-0.0956, 0.0288, 0.0], [-0.9972, 0.0743, 0.0], [-0.0743, -0.9972, 0.0], [0.0, 0.0, 1.0])  # body
H = pr.head_frame([-0.3357, 0.0367, 0.17], [-0.5196, -0.0355, 0.1281])  # back of the skull -> nose tip
S_CORNER = 0.095


def mouth_height(s):  # the crease along the muzzle, a little lower towards the front
    return -0.022 - 0.15 * (np.asarray(s, float) - 0.10)


pr.cut_mouth(mesh, H, S_CORNER, mouth_height, l_max=0.07)

B = pr.Bones()
P, Q = D.pt, H.pt
ATLAS = Q(0, 0, 0)
B.chain(["pelvis", "lumbar1", "lumbar2", "thorax", "withers"],
        [P(-.36, 0, .07), P(-.26, 0, .10), P(-.15, 0, .11), P(-.05, 0, .11), P(.10, 0, .11), P(.15, 0, .11)], None)
B.chain([f"neck{i}" for i in range(1, 5)], pr.resample([P(.15, 0, .11), P(.20, .005, .14), ATLAS], 4), "withers")
B.bone("head", ATLAS, Q(.16, 0, .012), "neck4")
B.bone("jaw", Q(.035, 0, -.03), Q(.165, 0, -.042), "head")  # temporomandibular joint to chin
B.bone("lower_lip", Q(.165, 0, -.042), Q(.185, 0, -.032), "jaw")
for s, sg in (("L", 1), ("R", -1)):
    B.bone(f"upper_lip_{s}", Q(.12, sg * .03, -.012), Q(.18, sg * .02, -.015), "head")
# ears: the highest point on each side of the skull; the root at least 4/1000 inside the surface, near the tip
es, el, eh = H.coords(mesh.wpos)
for s, sg in (("L", 1), ("R", -1)):
    m = (es > -0.05) & (es < 0.08) & (eh > 0.08) & (sg * el > 0)
    i = np.where(m)[0][np.argmax(eh[m])]
    tip = mesh.wpos[i]
    cands = [Q(es[i] + ds, el[i] - sg * dl, eh[i] - dh) for ds in np.arange(-0.02, 0.025, 0.005)
             for dl in np.arange(0.0, 0.04, 0.005) for dh in np.arange(0.04, 0.1, 0.005)]
    root = min((c for c in cands if mesh.depth(c) >= 0.006), key=lambda c: np.linalg.norm(np.array(c) - tip))
    B.bone(f"ear_{s}", root, tuple(tip + 0.004 * (np.array(root) - tip) / np.linalg.norm(np.array(root) - tip)), "head")
B.chain([f"tail{i}" for i in range(1, 6)],
        [P(-.41, .02, .09), P(-.455, .02, .02), P(-.49, .01, -.05), P(-.525, 0, -.11), P(-.537, -.005, -.175),
         P(-.545, -.01, -.245)], "pelvis")
LEGS_F = {"R": [P(.05, -.08, .10), P(.15, -.10, .02), P(.055, -.11, -.09), P(.075, -.108, -.27), P(.10, -.115, -.305),
                P(.14, -.125, -.325)],
          "L": [P(.06, .03, .10), P(.17, .04, .02), P(.085, .045, -.09), P(.115, .04, -.27), P(.14, .038, -.305),
                P(.19, .036, -.325)]}
LEGS_H = {"R": [P(-.33, -.04, .04), P(-.26, -.062, -.08), P(-.36, -.058, -.20), P(-.35, -.065, -.29),
                P(-.305, -.081, -.325)],
          "L": [P(-.33, .07, .04), P(-.25, .085, -.08), P(-.365, .105, -.205), P(-.365, .12, -.29),
                P(-.32, .126, -.325)]}
for s in ("L", "R"):
    B.chain([f"{b}_{s}" for b in ("scapula", "humerus", "radius", "metacarpus", "paw_f")], LEGS_F[s], "withers")
for s in ("L", "R"):
    B.chain([f"{b}_{s}" for b in ("femur", "tibia", "metatarsus", "paw_h")], LEGS_H[s], "pelvis")
JOINTS = list(B.d)
B.bone("h_belly", P(-.12, 0, -.02), P(-.12, 0, -.08), "thorax")  # weight-only helpers, folded in below
B.bone("h_sternum", P(.13, 0, -.04), P(.16, 0, -.09), "thorax")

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
HINGE["jaw"] = ("down", (-2, 45), 0, 6)
BALL = {"lumbar1": 12, "lumbar2": 12, "thorax": 6, "withers": 10, "head": 40, "lower_lip": 15, "upper_lip_L": 15,
        "upper_lip_R": 15, "scapula_L": 20, "scapula_R": 20, "ear_L": 50, "ear_R": 50,
        **{f"neck{i}": 22 for i in range(1, 5)}, "tail1": 35, **{f"tail{i}": 40 for i in range(2, 6)}}
limits, roll_axis = pr.ranges(B, HINGE, BALL, JOINTS, "pelvis", {"fwd": D.f, "back": -D.f, "down": -H.u},
                              lambda name: H.l if name == "jaw" else D.l)


def fold(W, wco, ix):
    bs, _, _ = D.coords(wco)
    s = np.clip((bs + .15) / .15, 0, 1)
    s = s * s * (3 - 2 * s)  # the belly follows the abdomen behind the ribs and the rib cage in front
    W[:, ix("thorax")] += W[:, ix("h_belly")] * s + W[:, ix("h_sternum")]
    W[:, ix("lumbar2")] += W[:, ix("h_belly")] * (1 - s)
    hs, _, _ = H.coords(wco)  # throat behind the jaw joint follows the neck
    keep = np.clip((hs - .02) / .05, 0, 1)
    keep = keep * keep * (3 - 2 * keep)
    W[:, ix("neck4")] += W[:, ix("jaw")] * (1 - keep)
    W[:, ix("jaw")] *= keep


rig = pr.armature_and_weights(mesh, B, roll_axis, JOINTS, "wolf_rig", fold, ("h_belly", "h_sternum"))
mouth = pr.mouth_bag(mesh, H, (0.14, 0.0, -0.02), (0.035, 0.03, 0.025), mouth_height, rig, band=0.02)
pr.add_constraints(rig, limits)
print("joints outside the surface:", pr.joints_outside(mesh, B, JOINTS))
pr.export(out_dir, mesh, rig, mouth, limits, JOINTS, "scripts/real/blender_wolf_rig_prior.py", "wolf_asset.glb",
          "wolf_rig.blend")

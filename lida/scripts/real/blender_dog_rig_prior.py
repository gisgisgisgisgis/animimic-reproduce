"""Dog rig with motion priors for the paper's puppy (ref_4, frame-0 mesh from Hunyuan3D-2 with the fitted field of view,
data/paper_dog_h2_fov): joints for what a dog moves, and how far each one may turn. Same steps as the camel
(scripts/real/blender_camel_rig_prior.py, shared code in scripts/real/prior_rig.py).

From dog anatomy and behaviour, and from what the clip shows (the puppy pants with its mouth open, its long ears flip
up, it turns its head, lifts a front paw and wags its tail):
- Mouth cut along the crease the mesh already has (the "smile", at 0.142 in the body frame), a jaw hinged at the
  temporomandibular joint that opens up to 45 degrees (panting, yawning), upper lips (flews) and a lower lip. The throat
  behind the jaw joint follows the neck, not the jaw; a closed bag inside the muzzle is the mouth interior.
- Long floppy ears with 3 joints each, wide ranges (an ear can flip over); a 5-joint neck and an atlas joint that
  turns the head up to 40 degrees; a 5-joint tail that wags.
- Digitigrade legs: scapula, shoulder, elbow (bends forward only), carpus (bends back only; dogs hyperextend it a
  little in stance), paw; hip, stifle (bends back only), hock (bends forward only), paw. Up to 5 degrees off each
  hinge, 15 at shoulder and hip.
- A short spine: two lumbar joints (12 degrees), a rib cage (6), withers (10).
Body frame: forward (s) from tail to head, left (l), up (h), measured on this mesh (it stands at about 45 degrees in
the horizontal plane); the mesh is left-right symmetric.

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python scripts/real/blender_dog_rig_prior.py \
      -- data/paper_dog_h2_fov/input_baked.glb data/paper_dog_h2_fov_prior
writes <out>/rigged.glb, <out>/dog_asset.glb, <out>/joint_limits.json and <out>/dog_rig.blend. Tested with Blender 5.2.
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
D = pr.Frame([0.0798, 0.0516, 0.0], [-0.6504, -0.7596, 0.0], [0.7596, -0.6504, 0.0], [0.0, 0.0, 1.0])
S_CORNER = 0.50  # mouth corners, along the body axis


def mouth_height(s):  # the crease on the muzzle
    return np.full_like(np.asarray(s, float), 0.142)


pr.cut_mouth(mesh, D, S_CORNER, mouth_height, l_max=0.12)

B = pr.Bones()
P = D.pt
ATLAS = P(0.33, 0, 0.25)
B.chain(["pelvis", "lumbar1", "lumbar2", "thorax", "withers"],
        [P(-.22, 0, .04), P(-.13, 0, .07), P(-.05, 0, .08), P(.03, 0, .085), P(.17, 0, .085), P(.24, 0, .08)], None)
B.chain([f"neck{i}" for i in range(1, 6)], pr.resample([P(.24, 0, .08), P(.27, 0, .13), P(.30, 0, .19), ATLAS], 5),
        "withers")
B.bone("head", ATLAS, P(.52, 0, .21), "neck5")
B.bone("jaw", P(.40, 0, .17), P(.525, 0, .125), "head")  # temporomandibular joint to chin
B.bone("lower_lip", P(.525, 0, .125), P(.55, 0, .134), "jaw")
for s, sg in (("L", 1), ("R", -1)):
    B.bone(f"upper_lip_{s}", P(.50, sg * .045, .16), P(.55, sg * .035, .152), "head")
    # ear flap centre line (centroids of the flap across its width, measured on the mesh)
    B.chain([f"ear{i}_{s}" for i in (1, 2, 3)],
            [P(.375, sg * .08, .325), P(.37, sg * .17, .326), P(.355, sg * .26, .318), P(.385, sg * .345, .292)], "head")
B.chain([f"tail{i}" for i in range(1, 6)],
        [P(-.26, 0, .115), P(-.33, 0, .12), P(-.40, 0, .12), P(-.47, 0, .112), P(-.53, 0, .105), P(-.585, 0, .10)],
        "pelvis")
for s, sg in (("L", 1), ("R", -1)):
    B.chain([f"{b}_{s}" for b in ("scapula", "humerus", "radius", "metacarpus", "paw_f")],
            [P(.17, sg * .07, .06), P(.29, sg * .10, -.05), P(.22, sg * .118, -.17), P(.25, sg * .12, -.32),
             P(.285, sg * .122, -.37), P(.36, sg * .125, -.39)], "withers")
for s, sg in (("L", 1), ("R", -1)):
    B.chain([f"{b}_{s}" for b in ("femur", "tibia", "metatarsus", "paw_h")],
            [P(-.20, sg * .10, 0), P(-.16, sg * .118, -.16), P(-.305, sg * .12, -.285), P(-.27, sg * .12, -.375),
             P(-.19, sg * .12, -.395)], "pelvis")
JOINTS = list(B.d)
B.bone("h_belly", P(0, 0, -.08), P(0, 0, -.16), "thorax")  # weight-only helpers, folded in below
B.bone("h_sternum", P(.24, 0, -.08), P(.27, 0, -.14), "thorax")

HINGE = {}
for s in "LR":
    HINGE[f"humerus_{s}"] = ("fwd", None, 55, 15)          # shoulder
    HINGE[f"radius_{s}"] = ("fwd", (15, 140), 30, 5)        # elbow: bends forward only
    HINGE[f"metacarpus_{s}"] = ("back", (-15, 150), 0, 5)   # carpus: bends back; a little hyperextension in stance
    HINGE[f"paw_f_{s}"] = ("back", None, 45, 10)            # toes
    HINGE[f"femur_{s}"] = ("fwd", None, 55, 15)             # hip
    HINGE[f"tibia_{s}"] = ("back", (15, 140), 30, 5)        # stifle: bends back only
    HINGE[f"metatarsus_{s}"] = ("fwd", (10, 140), 35, 5)    # hock: bends forward only
    HINGE[f"paw_h_{s}"] = ("back", None, 45, 10)
HINGE["jaw"] = ("down", (-2, 45), 0, 6)  # panting and yawning; a little side-to-side
BALL = {"lumbar1": 12, "lumbar2": 12, "thorax": 6, "withers": 10, "head": 40, "lower_lip": 15, "upper_lip_L": 15,
        "upper_lip_R": 15, "scapula_L": 20, "scapula_R": 20, **{f"neck{i}": 22 for i in range(1, 6)},
        **{f"ear{i}_{s}": m for s in "LR" for i, m in ((1, 70), (2, 50), (3, 40))},
        "tail1": 35, **{f"tail{i}": 40 for i in range(2, 6)}}
limits, roll_axis = pr.ranges(B, HINGE, BALL, JOINTS, "pelvis", {"fwd": D.f, "back": -D.f, "down": -D.u},
                              lambda name: D.l)


def fold(W, wco, ix):
    bs, _, bh = D.coords(wco)
    s = np.clip((bs + .08) / .15, 0, 1)
    s = s * s * (3 - 2 * s)  # the belly follows the abdomen behind the ribs and the rib cage in front
    W[:, ix("thorax")] += W[:, ix("h_belly")] * s + W[:, ix("h_sternum")]
    W[:, ix("lumbar2")] += W[:, ix("h_belly")] * (1 - s)
    # Heat weighting gives the throat to the jaw, the nearest bone; the throat skin behind the temporomandibular joint
    # follows the neck instead (fades from the jaw to the top of the neck between s 0.38 and 0.45).
    keep = np.clip((bs - .38) / .07, 0, 1)
    keep = keep * keep * (3 - 2 * keep)
    W[:, ix("neck5")] += W[:, ix("jaw")] * (1 - keep)
    W[:, ix("jaw")] *= keep


rig = pr.armature_and_weights(mesh, B, roll_axis, JOINTS, "dog_rig", fold, ("h_belly", "h_sternum"))
# the nose reaches below the mouth line, so a shrunken copy of the muzzle cannot fill it: a closed bag instead
mouth = pr.mouth_bag(mesh, D, (0.522, 0.0, 0.148), (0.035, 0.055, 0.036), mouth_height, rig, band=0.03)
pr.add_constraints(rig, limits)
print("joints outside the surface:", pr.joints_outside(mesh, B, JOINTS))
pr.export(out_dir, mesh, rig, mouth, limits, JOINTS, "scripts/real/blender_dog_rig_prior.py", "dog_asset.glb",
          "dog_rig.blend")

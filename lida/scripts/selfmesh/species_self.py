"""Body recipes for the self-built meshes, in the procedural_animals format (pa/anatomy.py): joint table + primitive
dimensions, model space X forward, Y left, Z up, metres, ground at z = 0, standing rest pose. `ART` adds what the
anatomy recipe does not have: a mouth that opens (lip line, oral cavity, tongue) and eyes that close (eyeball, socket,
eyelid fissure), all in the head frame (origin = occiput, x = towards the nose, z = up, y = left), in metres.

PUPPY: a ~10-week Labrador-type puppy (withers ~0.28 m): big round skull, short muzzle, wide floppy ears, short thick
legs, big paws, chubby body. Proportions start from the greyhound recipe of procedural_animals and are changed to a
puppy's; the fit to the video's first frame (fit_selfmesh.py) moves the joints and scales the parts.
"""
import numpy as np

V = np.array

PUPPY = dict(
    name="puppy",
    scale=1.0,  # blend radii scale (puppy fur: soft, round unions)
    joints=dict(
        nose=(0.300, 0, 0.300), occiput=(0.188, 0, 0.330), neckMid=(0.168, 0, 0.292),
        neckBase=(0.140, 0, 0.250), chestMid=(0.090, 0, 0.255), thoraxRear=(0.020, 0, 0.262),
        lumbarMid=(-0.060, 0, 0.266), lumbosacral=(-0.120, 0, 0.262), tailBase=(-0.170, 0, 0.255),
        jawHinge=(0.205, 0, 0.302), jawTip=(0.286, 0, 0.279),
        scapTop=(0.100, 0.030, 0.285), shoulder=(0.150, 0.050, 0.200), elbow=(0.110, 0.055, 0.145),
        wrist=(0.115, 0.050, 0.052), mcp=(0.120, 0.050, 0.022), ftoe=(0.142, 0.050, 0.008),
        hip=(-0.135, 0.050, 0.215), knee=(-0.100, 0.060, 0.140), hock=(-0.155, 0.050, 0.075),
        mtp=(-0.155, 0.048, 0.022), htoe=(-0.135, 0.048, 0.008),
        earBase=(0.205, 0.036, 0.346), earTip=(0.190, 0.098, 0.326), eye=(0.2637, 0.028, 0.3239),
    ),
    tail=dict(seg=[0.026] * 6, ang=[12, 16, 16, 12, 8, 4]),
    dims=dict(
        torso=dict(
            k=dict(default=0.022, withers=0.016, loin=0.02),
            parts=dict(
                chest=("chestMid", "thoraxRear", 0.3, -0.036, (0.075, 0.056, 0.066), "spine3"),
                brisket=("neckBase", "chestMid", 0.55, -0.062, (0.040, 0.042, 0.046), "chest"),
                withers=("chestMid", "thoraxRear", 0.0, 0.010, (0.050, 0.030, 0.026), "chest"),
                ribs_rear=("thoraxRear", "lumbarMid", 0.0, -0.040, (0.062, 0.056, 0.060), "spine2"),
                belly=("thoraxRear", "lumbarMid", 0.7, -0.046, (0.060, 0.050, 0.046), "spine1"),
                loin=("lumbarMid", "lumbosacral", 0.3, 0.000, (0.050, 0.042, 0.036), "spine1"),
                croup=("lumbosacral", "tailBase", 0.2, -0.010, (0.050, 0.046, 0.040), "pelvis"),
                rump=("lumbosacral", "tailBase", 0.75, -0.035, (0.036, 0.042, 0.046), "pelvis"),
            ),
            topline=[("neckBase", "chestMid", 0.018, 0.018, 0.012, "chest"),
                     ("chestMid", "lumbosacral", 0.018, 0.018, 0.005, "spine2"),
                     ("lumbosacral", "tailBase", 0.018, 0.015, 0.0, "pelvis")],
            paired=dict(
                scap_muscle=("scapTop", (0.02, -0.002, -0.035), (0.045, 0.016, 0.026), "scapTop>shoulder", "scapula", 0.02),
                haunch=("hip", (0.0, -0.004, -0.005), (0.052, 0.028, 0.046), (1, 0, -0.3), "femur", 0.02),
            ),
            paired_cones=dict(
                hamstring=("tailBase", (0.01, 0.02, -0.03), "knee", (-0.02, -0.003, -0.012), 0.025, 0.016, "femur", 0.015),
            ),
        ),
        neck=dict(base_off=V([0, 0, -0.005]), mid_off=V([0, 0, 0]), top_off=V([-0.006, 0, -0.012]),
                  r=(0.046, 0.041, 0.036), k=0.02,
                  throat=((0.5, V([0, 0, -0.02])), (0.6, V([0.0, 0, -0.022])), 0.026, 0.021)),
        head=dict(
            local=True,
            parts=dict(
                cranium=(0.28, (0, 0, 0.010), (0.052, 0.046, 0.046), 0.012, "head"),
                forehead=(0.52, (0, 0, 0.012), (0.036, 0.036, 0.030), 0.010, "head"),
                nosepad=(0.985, (0, 0, 0.003), (0.008, 0.0115, 0.0095), 0.004, "head"),
                chin=(0.80, (0, 0, -0.036), (0.020, 0.012, 0.007), 0.006, "jaw"),
            ),
            cones=dict(
                muzzle=(0.55, (0, 0, -0.004), 0.95, (0, 0, -0.002), 0.024, 0.015, 0.010, "head"),
                bridge=(0.50, (0, 0, 0.012), 0.93, (0, 0, 0.007), 0.016, 0.010, 0.008, "head"),
            ),
            paired=dict(
                cheek=(0.42, (0, 0.030, -0.010), (0.034, 0.018, 0.024), 0.012, None),
                browridge=(0.66, (0, 0.021, 0.018), (0.016, 0.010, 0.008), 0.008, None),
                lip=(0.80, (0, 0.013, -0.022), (0.022, 0.009, 0.010), 0.006, None),
            ),
            jaw=dict(off0=V([0, 0, -0.010]), off1=V([-0.004, 0, -0.004]), r=(0.017, 0.010), k=0.010),
            ear=dict(r=(0.004, 0.021, 0.0042), up=(0, 0, 1), k=0.006, root=(0.012, 0.012, 0.010)),
        ),
        fore=dict(
            cones=dict(
                humerus=("shoulder", "elbow", 0.05, 1, 0.022, 0.018, "humerus", 0.012, (0, -0.004, 0)),
                forearm=("elbow", "wrist", 0, 1, 0.017, 0.013, "radius", 0.006, (0, 0, 0)),
                metacarpus=("wrist", "mcp", 0, 1, 0.013, 0.013, "metacarpus", 0.004, (0, 0, 0)),
            ),
            bulges=dict(
                triceps=("shoulder", "elbow", 0.5, (-0.008, -0.004, 0), (0.035, 0.017, 0.022), "humerus", 0.012),
                forearm_m=("elbow", "wrist", 0.3, (0, 0, 0), (0.035, 0.016, 0.016), "radius", 0.008),
                carpus=("wrist", "mcp", 0.0, (0, 0, 0), (0.014, 0.014, 0.014), "metacarpus", 0.005),
            ),
        ),
        hind=dict(
            cones=dict(
                femur=("hip", "knee", 0, 1, 0.028, 0.020, "femur", 0.015, (0, 0, 0)),
                tibia=("knee", "hock", 0, 1, 0.018, 0.012, "tibia", 0.006, (0, 0, 0)),
                metatarsus=("hock", "mtp", 0, 1, 0.012, 0.012, "metatarsus", 0.004, (0, 0, 0)),
            ),
            bulges=dict(
                thigh=("hip", "knee", 0.4, (0.006, 0, 0), (0.050, 0.026, 0.038), "femur", 0.015),
                calf=("knee", "hock", 0.3, (-0.010, 0, 0), (0.040, 0.016, 0.020), "tibia", 0.010),
                hockpt=("hock", "mtp", 0.0, (-0.005, 0, 0.002), (0.012, 0.010, 0.010), "metatarsus", 0.005),
            ),
        ),
        foot=dict(kind="paw", pad_u=0.4, pad_dz=-0.002, pad_r=(0.022, 0.016, 0.012), k=0.006,
                  toes=[(-0.004, 0.011), (0.004, 0.004), (0.004, -0.004), (-0.004, -0.011)],
                  toe_r=(0.010, 0.007, 0.0075), toe_k=0.004),
        tail=dict(r=[0.012, 0.006], k=0.004),
    ),
)

# Articulation of the head (head frame, metres). Mouth: the lip line is a thin slit from the mouth corner to past the
# front of the lips, `half_gap` thick at rest (so the lips are separate surfaces); behind it the oral cavity; the
# tongue lies on the cavity floor and belongs to the jaw. Eye: the eyeball (radius r_eye) sits in a socket `gap`
# larger; the lids are a shell `lid` thick around the socket, opened by the fissure (an almond slot `fissure` =
# (half length, half height) facing `out`); lids turn about the fissure's horizontal axis through the eye centre.
ART = dict(
    puppy=dict(
        mouth=dict(corner=0.074, front=0.124, z=-0.0205, half_gap=0.0016, half_width=0.032, tilt_deg=4.0,
                   cavity=dict(x=0.084, z=-0.022, r=(0.030, 0.0115, 0.0070)),
                   tongue=dict(x=0.082, z=-0.0262, r=(0.026, 0.0095, 0.0042)),
                   k=0.0015, kc=0.002, lip_depth=0.008),
        # v3 (2026-12-06, after the first Stage 1): eyes seated in the face (no lid ring standing out), a rounder
        # opening, a big dark-brown iris filling it like the video's puppy, a dark rim (rim: lid_inside band in
        # voxels), a shut mouth that shows a dark line (red only 8 mm inside), tongue further back; the template eye
        # moved 7 mm forward and 4.4 mm down in the head (fit residuals of v1). v1 had eye (0.258, 0.028, 0.330),
        # browridge u 0.60 / z 0.022, tongue x 0.088 r 0.028, fissure (0.0105, 0.0047), k 0.003, iris 38, pupil 17,
        # no seat, no lip_depth, no rim.
        # v4 (2026-12-06, after Stage 1 on v3): the eyes face forward like a puppy's (31 deg off the head's axis, was
        # out (0.55, 0.80, 0.18) = 55 deg). Frame 0 is a side view and could not tell; in the video's frontal frames
        # (7-11) the v3 eyes were hidden behind the brow and only the lid rims showed.
        eye=dict(r_eye=0.0095, gap=0.0012, lid=0.0026, out=(0.82, 0.50, 0.15), fissure=(0.0095, 0.0060), k=0.005,
                 kc=0.0012, close_deg=30.0, seat=0.5, iris_deg=72, pupil_deg=28, sphere_res=14, rim=1.8),
        palette={3: (196, 184, 168), 4: (74, 45, 27), 5: (14, 9, 8), 6: (70, 48, 36), 8: (45, 32, 28)},
        blend_tags=(6, 8),
    ),
    # cow, head frame of COW (occiput -> nose 0.117): mouth line low on the muzzle, front higher; lateral eyes with a
    # big dark iris; the pink nose plate keeps its baked colour (palette 7: None)
    cow=dict(
        mouth=dict(corner=0.090, front=0.126, z=-0.010, half_gap=0.0016, half_width=0.026, tilt_deg=15.0,
                   cavity=dict(x=0.098, z=-0.012, r=(0.022, 0.010, 0.0055)),
                   tongue=dict(x=0.096, z=-0.0155, r=(0.018, 0.008, 0.0035)),
                   k=0.0015, kc=0.002, lip_depth=0.008),
        # v2 (2026-12-06, after the first render): smaller eye with a narrow almond opening and an iris filling it
        # (v1: r_eye 0.0055, gap 0.0008, lid 0.0022, fissure (0.0058, 0.0034), iris 55, pupil 25 -> a white ring),
        # pinkish lips and red only 8 mm inside (v1: lip (110, 80, 80), lip_depth 0.003, tongue x 0.100 r 0.020)
        eye=dict(r_eye=0.0045, gap=0.0007, lid=0.0020, out=(0.30, 0.95, 0.10), fissure=(0.0050, 0.0024), k=0.004,
                 kc=0.001, close_deg=30.0, seat=0.5, iris_deg=75, pupil_deg=32, sphere_res=12, band=0.004, rim=1.5),
        palette={2: (150, 105, 112), 3: (62, 46, 38), 4: (40, 27, 20), 5: (10, 8, 7), 6: (40, 30, 26), 7: None,
                 8: (175, 135, 135)},
        blend_tags=(6, 8),
    ),
)

# COW: a polled red-and-white dairy cow (Simmental type, the DAVIS "cows" clip) with a neck strap and a bell.
# Built at a quarter of real size (withers 1.43 m -> 0.357) so the meshing grid, blend radii and the head's mouth and
# eye parts work at the same voxel size as the puppy; the fit's similarity transform scales it to the video. Joints
# measured on frame 0 (side view, 5.2 mm/px at the withers) and set to a standing pose; deep barrel, long head held
# low, lateral ears, cloven hooves, a long tail with a switch. The bell hangs from its own bone so it can swing.
COW = dict(
    name="cow",
    scale=1.0,
    joints=dict(
        nose=(0.340, 0, 0.2175), occiput=(0.260, 0, 0.3025), neckMid=(0.215, 0, 0.300),
        neckBase=(0.1625, 0, 0.280), chestMid=(0.1175, 0, 0.3175), thoraxRear=(0.0, 0, 0.320),
        lumbarMid=(-0.085, 0, 0.325), lumbosacral=(-0.1375, 0, 0.325), tailBase=(-0.1825, 0, 0.315),
        jawHinge=(0.2725, 0, 0.260), jawTip=(0.3325, 0, 0.2025),
        scapTop=(0.110, 0.030, 0.3375), shoulder=(0.195, 0.050, 0.220), elbow=(0.150, 0.0525, 0.1625),
        wrist=(0.1425, 0.0425, 0.085), mcp=(0.1425, 0.040, 0.0325), ftoe=(0.1575, 0.040, 0.004),
        hip=(-0.1225, 0.050, 0.260), knee=(-0.0725, 0.055, 0.1875), hock=(-0.1375, 0.040, 0.1125),
        mtp=(-0.140, 0.0375, 0.030), htoe=(-0.1275, 0.0375, 0.004),
        earBase=(0.265, 0.025, 0.3075), earTip=(0.250, 0.072, 0.285), eye=(0.3025, 0.024, 0.2775),
    ),
    extra_joints=dict(bellTop=(0.2445, 0, 0.207), bell=(0.2445, 0, 0.1875)),
    extra_bones=[("bell", "bellTop", "bell", "neck2")],
    tail=dict(seg=[0.0275] * 9, ang=[-50, -78, -86, -89, -90, -90, -90, -90, -90]),
    dims=dict(
        torso=dict(
            k=dict(default=0.02, withers=0.014, loin=0.018),
            parts=dict(
                chest=("chestMid", "thoraxRear", 0.3, -0.0675, (0.125, 0.075, 0.0925), "spine3"),
                brisket=("neckBase", "chestMid", 0.4, -0.0825, (0.045, 0.05, 0.055), "chest"),
                withers=("chestMid", "thoraxRear", 0.0, 0.020, (0.080, 0.025, 0.020), "chest"),
                ribs_rear=("thoraxRear", "lumbarMid", 0.0, -0.070, (0.1125, 0.085, 0.0975), "spine2"),
                belly=("thoraxRear", "lumbarMid", 0.6, -0.095, (0.100, 0.0825, 0.075), "spine1"),
                loin=("lumbarMid", "lumbosacral", 0.3, 0.005, (0.0625, 0.055, 0.025), "spine1"),
                croup=("lumbosacral", "tailBase", 0.2, -0.015, (0.065, 0.060, 0.040), "pelvis"),
                rump=("lumbosacral", "tailBase", 0.8, -0.055, (0.035, 0.055, 0.065), "pelvis"),
            ),
            topline=[("chestMid", "lumbosacral", 0.020, 0.020, 0.020, "spine2"),
                     ("lumbosacral", "tailBase", 0.020, 0.015, 0.010, "pelvis")],
            paired=dict(
                scap_muscle=("scapTop", (0.02, -0.005, -0.045), (0.060, 0.018, 0.035), "scapTop>shoulder", "scapula", 0.01),
                point_shoulder=("shoulder", (0.0, -0.008, 0.0), (0.025, 0.020, 0.025), (1, 0, 0), "humerus", 0.008),
                hooks=("hip", (0.02, -0.008, 0.040), (0.070, 0.033, 0.038), (1, 0, -0.1), "pelvis", 0.01),
                haunch=("hip", (-0.005, -0.005, -0.005), (0.070, 0.033, 0.070), (1, 0, -0.35), "femur", 0.01),
            ),
            paired_cones=dict(
                hamstring=("tailBase", (-0.01, 0.025, -0.055), "knee", (-0.045, -0.005, -0.025), 0.030, 0.018, "femur", 0.008),
            ),
        ),
        neck=dict(base_off=V([0, 0, 0.0]), mid_off=V([0, 0, 0.0]), top_off=V([0, 0, 0.0]), r=(0.05, 0.04, 0.03),
                  k=0.012, no_cones=True,
                  sections=[(0.0, 0.0, (0.055, 0.044, 0.085)), (0.3, -0.004, (0.050, 0.042, 0.077)),
                            (0.6, -0.010, (0.044, 0.038, 0.064)), (0.88, -0.014, (0.034, 0.034, 0.052))],
                  throat=((0.15, V([0.01, 0, -0.088])), (0.85, V([0.0, 0, -0.060])), 0.026, 0.018)),  # dewlap
        head=dict(
            local=True,
            parts=dict(
                cranium=(0.15, (0, 0, 0.006), (0.034, 0.031, 0.034), 0.007, "head"),
                forehead=(0.40, (0, 0, 0.012), (0.042, 0.028, 0.020), 0.006, "head"),
                muzzle=(0.84, (0, 0, -0.008), (0.026, 0.023, 0.025), 0.006, "head"),
                nosepad=(0.975, (0, 0, -0.005), (0.009, 0.021, 0.018), 0.003, "head"),
                chin=(0.84, (0, 0, -0.034), (0.017, 0.014, 0.009), 0.004, "jaw"),
            ),
            cones=dict(
                face=(0.30, (0, 0, 0.004), 0.84, (0, 0, -0.004), 0.030, 0.023, 0.006, "head"),
            ),
            paired=dict(
                cheek=(0.32, (0, 0.022, -0.030), (0.040, 0.014, 0.032), 0.006, None),
                browridge=(0.40, (0, 0.020, 0.019), (0.0125, 0.0075, 0.006), 0.003, None),
                lip=(0.84, (0, 0.016, -0.020), (0.022, 0.0085, 0.012), 0.003, None),
            ),
            jaw=dict(off0=V([0, 0, -0.020]), off1=V([-0.005, 0, 0.004]), r=(0.021, 0.013), k=0.006),
            ear=dict(r=(0.003, 0.018, 0.004), up=(1, 0, 0), k=0.003, root=(0.009, 0.009, 0.007)),
        ),
        fore=dict(
            cones=dict(
                humerus=("shoulder", "elbow", 0.05, 1, 0.026, 0.021, "humerus", 0.006, (0, -0.005, 0)),
                forearm=("elbow", "wrist", 0, 1, 0.0225, 0.014, "radius", 0.003, (0, 0, 0)),
                cannon=("wrist", "mcp", 0.05, 0.95, 0.0115, 0.0105, "metacarpus", 0.001, (0.0015, 0, 0)),
                pastern=("mcp", "ftoe", 0.05, 0.55, 0.0115, 0.011, "fpaw", 0.0015, (0, 0, 0)),
            ),
            bulges=dict(
                triceps=("shoulder", "elbow", 0.55, (-0.017, -0.005, 0), (0.050, 0.022, 0.033), "humerus", 0.008),
                forearm_m=("elbow", "wrist", 0.24, (0, 0, 0), (0.050, 0.024, 0.025), "radius", 0.005),
                carpus=("wrist", "mcp", 0.0, (0, 0, 0), (0.015, 0.014, 0.016), "metacarpus", 0.002),
                fetlock=("wrist", "mcp", 1.0, (-0.003, 0, 0), (0.014, 0.013, 0.014), "metacarpus", 0.002),
            ),
        ),
        hind=dict(
            cones=dict(
                femur=("hip", "knee", 0, 1, 0.033, 0.025, "femur", 0.008, (0, 0, 0)),
                tibia=("knee", "hock", 0, 0.92, 0.023, 0.014, "tibia", 0.0025, (0, 0, 0)),
                achilles=("knee", "hock", 0.35, 1.0, 0.011, 0.009, "tibia", 0.002, (-0.0140, 0, 0)),
                cannon=("hock", "mtp", 0.08, 0.95, 0.0115, 0.0105, "metatarsus", 0.001, (0.0015, 0, 0)),
                pastern=("mtp", "htoe", 0.05, 0.55, 0.0115, 0.011, "hpaw", 0.0015, (0, 0, 0)),
            ),
            bulges=dict(
                thigh=("hip", "knee", 0.45, (0.0125, 0, 0), (0.080, 0.033, 0.045), "femur", 0.01),
                gaskin=("knee", "hock", 0.3, (-0.0085, 0, 0), (0.055, 0.024, 0.031), "tibia", 0.006),
                hockpt=("hock", "mtp", 0.0, (-0.011, 0, 0.0075), (0.017, 0.013, 0.015), "metatarsus", 0.0025),
                fetlock=("hock", "mtp", 1.0, (-0.003, 0, 0), (0.014, 0.013, 0.014), "metatarsus", 0.002),
            ),
        ),
        foot=dict(kind="cloven", coronet_u=0.5, hoof_r=(0.012, 0.015), sole_z=0.002, length=0.030, claw_dy=0.0072,
                  claw_r=(0.016, 0.0075, 0.0090), base_r=(0.014, 0.012, 0.004), k=0.0015, toe_k=0.0015),
        tail=dict(r=[0.0065, 0.0035], k=0.0015),
        switch=[(6, 0.5, (0.018, 0.009, 0.009)), (7, 0.5, (0.018, 0.0125, 0.0125)), (8, 0.5, (0.016, 0.011, 0.011))],
        bell=dict(r=(0.018, 0.017, 0.019), strap=0.0045, k=0.002),
    ),
)


def _cow_extras(b, J, D):
    """Tail switch (hair tuft on the last tail bones) and the bell with its strap."""
    for i, u, r in D["switch"]:
        a, c = J["tail%d" % i], J["tail%d" % (i + 1)]
        b.E(a + (c - a) * u, r, "tail%d" % i, "tail", 0.003, along=c - a, up=np.array([1.0, 0, 0]), tag="switch")
    bl = D["bell"]
    b.E(J["bell"], bl["r"], "bell", "torso", bl["k"], tag="bell")
    b.C(J["bellTop"] + np.array([0, 0, 0.012]), J["bell"], bl["strap"], bl["strap"], "bell", "torso", bl["k"], tag="strap")


COW["extras"] = [_cow_extras]

SPECIES = dict(puppy=PUPPY, cow=COW)

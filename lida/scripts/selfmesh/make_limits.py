"""joint_limits.json for a self-built rig (format of animamimic/limits.py, same ranges as the puppy prior rig in
scripts/real/blender_dog_rig_prior.py, computed like scripts/real/prior_rig.ranges but in glTF world axes).
Hinges turn about the body's left-right axis made perpendicular to the bone; the jaw about the head's left-right axis;
the eyelids about their fissure axis (upper lid closes with a positive turn, lower lid with a negative one).
  python scripts/selfmesh/make_limits.py --npz outputs/selfmesh/puppy_fitted.npz --fit outputs/selfmesh/puppy_fit.json \
      --species puppy --out data/paper_dog_selfmesh/joint_limits.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


HINGE = {}
for s in "LR":
    HINGE[f"humerus{s}"] = ("fwd", None, 55, 15)
    HINGE[f"radius{s}"] = ("fwd", (15, 140), 30, 5)
    HINGE[f"metacarpus{s}"] = ("back", (-15, 150), 0, 5)
    HINGE[f"fpaw{s}"] = ("back", None, 45, 10)
    HINGE[f"femur{s}"] = ("fwd", None, 55, 15)
    HINGE[f"tibia{s}"] = ("back", (15, 140), 30, 5)
    HINGE[f"metatarsus{s}"] = ("fwd", (10, 140), 35, 5)
    HINGE[f"hpaw{s}"] = ("back", None, 45, 10)
HINGE["jaw"] = ("down", (-3, 45), 0, 6)
BALL = {"spine1": 12, "spine2": 12, "spine3": 8, "chest": 8, "neck1": 25, "neck2": 25, "head": 40, "earL": 60,
        "earR": 60, "scapulaL": 20, "scapulaR": 20, "tail0": 35}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--fit", required=True)
    ap.add_argument("--species", default="puppy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.npz)
    names = [str(n) for n in d["bone_names"]]
    heads, tails, parents = d["bone_heads"], d["bone_tails"], d["bone_parents"]
    R = np.array(json.load(open(a.fit))["transform"]["R"])
    lat, fwd, up = R @ [0, 1.0, 0], R @ [1.0, 0, 0], R @ [0, 0, 1.0]
    toward = {"fwd": fwd, "back": -fwd, "down": -up}
    direction = lambda i: unit(tails[i] - heads[i])
    from build_fitted import fitted_model
    m, _ = fitted_model(a.species, json.load(open(a.fit)))
    head_lat = R @ m.H[:, 1]
    limits = {}
    for name, (flex, rng, sym, off) in HINGE.items():
        i = names.index(name)
        dvec = direction(i)
        L = head_lat if name == "jaw" else lat
        n = unit(L - (L @ dvec) * dvec)
        sgn = 1.0 if np.cross(n, dvec) @ toward[flex] > 0 else -1.0
        if rng is None:
            lo, hi, rest = -sym, sym, None
        else:
            p = direction(parents[i]) if flex != "down" else dvec
            p_ = unit(p - (p @ n) * n)
            d_ = unit(dvec - (dvec @ n) * n)
            rest = 0.0 if flex == "down" else math.degrees(math.atan2(n @ np.cross(p_, d_), p_ @ d_)) * sgn
            fmin, fmax = min(rng[0], rest - 3), max(rng[1], rest + 3)
            if sym:
                fmin = max(fmin, min(rest - sym, rest - 3))
            lo, hi = sorted((sgn * (fmin - rest), sgn * (fmax - rest)))
        limits[name] = {"type": "hinge", "axis": n.tolist(), "lo_deg": round(lo, 2), "hi_deg": round(hi, 2),
                        "off_deg": off, "flexion": flex, "flex_sign": int(sgn),
                        **({} if rest is None else {"rest_flexion_deg": round(rest, 1)})}
    for s in "LR":
        t = unit(R @ m.eye_frames[s][2])
        limits["lidU" + s] = {"type": "hinge", "axis": t.tolist(), "lo_deg": -5.0, "hi_deg": 40.0, "off_deg": 3,
                              "flexion": "close", "flex_sign": 1}
        limits["lidD" + s] = {"type": "hinge", "axis": t.tolist(), "lo_deg": -15.0, "hi_deg": 5.0, "off_deg": 3,
                              "flexion": "close", "flex_sign": -1}
    for name, mx in BALL.items():
        limits[name] = {"type": "ball", "max_deg": mx}
    if "bell" in names:  # a cow's bell swings on its strap
        limits["bell"] = {"type": "ball", "max_deg": 45}
    for name in names:
        if name.startswith("tail") and name not in limits:
            limits[name] = {"type": "ball", "max_deg": 40}
    json.dump({"note": "range of motion per joint, relative to the rest pose (scripts/selfmesh/make_limits.py); hinge: "
                       "rotation about `axis` (glTF axes, same as rigged.glb) limited to [lo_deg, hi_deg], plus at most "
                       "off_deg about any other axis; ball: at most max_deg about any axis; joints not listed are free",
               "joints": limits}, open(a.out, "w"), indent=1)
    print(f"{len(limits)} limited joints; free:", [n for n in names if n not in limits])


if __name__ == "__main__":
    main()

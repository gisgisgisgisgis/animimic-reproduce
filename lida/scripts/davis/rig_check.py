"""Is this a usable quadruped rig? Stricter than limb_pose.check_rig, which passed a five-legged elephant.

  legs      exactly four leg chains (limb_pose.find_limbs)
  feet      every foot of the mesh (connected piece of its lowest 12%) is over 90% one leg, one foot per leg (check_rig)
  quadrants along the body's long axis (seen from above) the feet split two and two with a clear gap, and in each pair
            one foot is on each side of the body's center line
  symmetry  in each pair the chains have the same number of joints (+-1) and lengths within 30%
  skin      every leg owns at least a third of the vertices of the average leg (a leg bound to the body owns few)

  python scripts/davis/rig_check.py data/davis_bon_bear [more seq dirs]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/davis")]
from far_legs import dominant_joint  # noqa: E402
from limb_pose import check_rig, find_limbs  # noqa: E402


def axes(V):
    p = V[:, [0, 2]] - V[:, [0, 2]].mean(0)
    w, e = np.linalg.eigh(p.T @ p)
    return e[:, 1], e[:, 0]  # long, lateral (in x-z)


def validate(seq):
    """seq: animamimic Sequence. Returns {"ok", "why": [...], "limbs", "front", "hind"} (front/hind: limb indices)."""
    V = seq.mesh.verts.cpu().numpy()
    J = seq.rig.joints.cpu().numpy()
    dom = dominant_joint(seq.rig)
    limbs = find_limbs(seq)
    why = []
    if len(limbs) != 4:
        why.append(f"{len(limbs)} legs")
    feet_ok, feet = check_rig(seq, limbs, dom)
    if not feet_ok:
        why.append("feet: " + "; ".join(feet))
    out = {"limbs": limbs, "feet": feet}
    if len(limbs) == 4:
        long, lat = axes(V)
        c = V[:, [0, 2]].mean(0)
        foot = np.array([J[ch[-1]][[0, 2]] - c for ch in limbs])
        s, l = foot @ long, foot @ lat
        order = np.argsort(s)
        span = np.ptp(V[:, [0, 2]] @ long)
        gap = (s[order[2]] - s[order[1]]) / span
        if gap < 0.15:
            why.append(f"feet do not split front/hind (gap {gap:.2f} of body length)")
        width = np.ptp(V[:, [0, 2]] @ lat)
        for name, pair in (("pair A", order[:2]), ("pair B", order[2:])):
            a, b = pair
            if l[a] * l[b] > 0 or abs(l[a] - l[b]) < 0.15 * width:
                why.append(f"{name}: feet on the same side ({l[a] / width:+.2f}, {l[b] / width:+.2f} of body width)")
            na, nb = len(limbs[a]), len(limbs[b])
            la, lb = (np.linalg.norm(np.diff(J[limbs[i]], axis=0), axis=1).sum() for i in (a, b))
            if abs(na - nb) > 1 or max(la, lb) / min(la, lb) > 1.3:
                why.append(f"{name}: legs differ ({na} vs {nb} joints, length {la:.3f} vs {lb:.3f})")
        own = np.array([int(torch.isin(dom, torch.tensor(ch[1:], device=dom.device)).sum()) for ch in limbs])
        if own.min() < own.mean() / 3:
            why.append(f"leg skin sizes {own.tolist()}")
        out |= {"pairs": [order[:2].tolist(), order[2:].tolist()], "skin_verts": own.tolist()}
    return out | {"ok": not why, "why": why}


def main():
    from animamimic.sequence import load_sequence
    dev = torch.device("cuda")
    for d in sys.argv[1:]:
        q = load_sequence(d, dev, 384, 0)
        r = validate(q)
        print(d, "OK" if r["ok"] else "NOT OK", "|", "; ".join(r["why"]) if r["why"] else r.get("skin_verts"), flush=True)


if __name__ == "__main__":
    main()

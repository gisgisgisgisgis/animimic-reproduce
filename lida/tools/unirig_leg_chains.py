"""For each UniRig seed: how many separate chains enter each leg from the trunk.
A foot = a cluster of ground-level leaf joints. A leg's joints = joints whose subtree reaches only that foot.
Entries = leg joints whose parent is not a leg joint of that foot. A normal leg has 1 entry; the far front leg of
seed 12345 is known to have 2 (one chain from the chest, one from the neck base).
  python leg_chains.py bones_all.json out.json"""
import json
import sys

import numpy as np

b = json.load(open(sys.argv[1]))
res = {}
for k, x in b.items():
    h = np.array(x["head"])
    p = x["parent"]
    J = len(p)
    ch = [[] for _ in range(J)]
    for j, pj in enumerate(p):
        if pj >= 0:
            ch[pj].append(j)
    z = h[:, 2]
    ground = z < z.min() + 0.15 * (z.max() - z.min())
    leaves = [j for j in range(J) if not ch[j] and ground[j]]
    feet = []
    for j in leaves:
        for f in feet:
            if np.linalg.norm(h[j, :2] - h[f[0], :2]) < 0.15:
                f.append(j)
                break
        else:
            feet.append([j])
    foot_of = {j: i for i, f in enumerate(feet) for j in f}
    depth = []
    for j in range(J):
        d, q = 0, p[j]
        while q >= 0:
            d, q = d + 1, p[q]
        depth.append(d)
    reach = [set() for _ in range(J)]
    for j in sorted(range(J), key=lambda j: -depth[j]):  # children before parents
        if j in foot_of:
            reach[j].add(foot_of[j])
        for c in ch[j]:
            reach[j] |= reach[c]
    legs = []
    for i, f in enumerate(feet):
        leg = {j for j in range(J) if reach[j] == {i}}
        ent = sorted(j for j in leg if p[j] not in leg)
        legs.append({"foot_x": round(float(h[f[0], 0]), 2), "foot_y": round(float(h[f[0], 1]), 2),
                     "entries": len(ent), "entry_parents": sorted({p[j] for j in ent}), "joints": len(leg)})
    legs.sort(key=lambda d: (d["foot_x"], d["foot_y"]))
    res[k] = {"joints": J, "feet": len(feet), "legs": legs}
    print(f"{k:7s} {J:3d} joints, {len(feet)} feet, entries per foot (x, y, n): "
          + "  ".join(f"({l['foot_x']:+.2f},{l['foot_y']:+.2f},{l['entries']})" for l in legs))
json.dump(res, open(sys.argv[2], "w"), indent=1)

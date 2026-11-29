"""How many joints of a fitted dense rig can be merged before the surface moves, without refitting.

Greedily merges the joint whose merge moves the surface least (animamimic/merge.py), all the way down to the
root, and records after each merge: the joints left, that merge's cost, and the total drift from the unmerged fit
(max and 99th percentile over vertices and frames, as % of the model size). Run in the project's .venv:

  python tests/merge_curve.py --seq data/real_camel_uniform --result outputs/real_camel_uniform/stage1.npz \
      --skin_smooth 30 --out outputs/real_camel_uniform/merge_curve
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.merge import merge_costs, posed  # noqa: E402
from animamimic.rig import smooth_skin_weights  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--skin_smooth", type=int, default=30, help="the value the fit used")
    ap.add_argument("--out", required=True, help="output prefix (.json, .png)")
    args = ap.parse_args()

    glb = RiggedGLB(Path(args.seq) / "rigged.glb")
    mesh, rig = glb.mesh(), glb.rig()
    rig = smooth_skin_weights(rig, mesh.verts, mesh.faces, args.skin_smooth)
    names = [glb.g.nodes[n].name or f"joint_{j}" for j, n in enumerate(glb.joint_nodes)]
    d = np.load(args.result)
    r6d, t = torch.from_numpy(d["r6d"]).float(), torch.from_numpy(d["t"]).float()
    K = rig.num_joints
    frozen = torch.zeros(K, dtype=torch.bool)
    start = posed(rig, mesh.verts, r6d, t, frozen)
    rows = [{"joints": K, "merged": None, "cost_pct": 0.0, "drift_max_pct": 0.0, "drift_p99_pct": 0.0}]
    tic = time.time()
    while True:
        alive = [j for j, p in enumerate(rig.parents) if p >= 0 and not frozen[j]]
        if not alive:
            break
        costs = merge_costs(rig, mesh.verts, r6d, t, frozen, alive)
        j = min(costs, key=costs.get)
        frozen[j] = True
        drift = (posed(rig, mesh.verts, r6d, t, frozen) - start).norm(dim=-1)
        rows.append({"joints": int((~frozen).sum()), "merged": names[j], "cost_pct": round(100 * costs[j], 4),
                     "drift_max_pct": round(100 * float(drift.max()), 4),
                     "drift_p99_pct": round(100 * float(torch.quantile(drift.flatten()[::7], 0.99)), 4)})
        if len(rows) % 10 == 0:
            print(rows[-1], f"{time.time() - tic:.0f}s", flush=True)
    json.dump(rows, open(f"{args.out}.json", "w"), indent=1, ensure_ascii=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = [r["joints"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(n, [r["drift_max_pct"] for r in rows], label="total drift, max vertex")
    ax.plot(n, [r["drift_p99_pct"] for r in rows], label="total drift, 99th pct vertex")
    ax.plot(n, [r["cost_pct"] for r in rows], label="cost of that merge", lw=0.8)
    ax.set_xlabel("joints left")
    ax.set_ylabel("% of model size")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{args.out}.png")
    print(f"wrote {args.out}.json/.png")


if __name__ == "__main__":
    main()

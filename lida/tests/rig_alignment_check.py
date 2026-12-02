"""Is a densified rig still aligned with its mesh? The joints it shares by name with the original rigged.glb must sit at
the same place relative to the mesh. Exits 1 if any moved by more than --tol (fraction of the model size).

  .venv/bin/python tests/rig_alignment_check.py data/real_camel/rigged.glb data/real_camel_uniform/rigged.glb
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.gltf_rig import RiggedGLB  # noqa: E402


def load(p):
    g = RiggedGLB(p)
    v = g.mesh().verts.numpy()
    size = (v.max(0) - v.min(0)).max()
    centre = (v.max(0) + v.min(0)) / 2
    return {g.g.nodes[n].name: (j - centre) / size for n, j in zip(g.joint_nodes, g.rig().joints.numpy())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("original")
    ap.add_argument("dense")
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    a, b = load(args.original), load(args.dense)
    shift = np.array([b[n] - a[n] for n in a if n in b])
    worst = float(np.abs(shift).max())
    print(f"{len(shift)} shared joints, mean shift {shift.mean(0).round(4)}, largest {worst:.4f} of the model size "
          f"({'ok' if worst <= args.tol else 'MISALIGNED'}, tol {args.tol})")
    sys.exit(worst > args.tol)


if __name__ == "__main__":
    main()

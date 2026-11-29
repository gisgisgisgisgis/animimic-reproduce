"""Turn ActionMesh's video+3D output (deformations_vertices.npy) into our result format (npz with "verts",
(T, V, 3)) so tests/compare_with_paper.py and tests/surface_distortion.py score it exactly like ours.

ActionMesh was given our rest mesh (data/<seq>/actionmesh/anchor_rest.glb, same vertices and order as rigged.glb),
and returns the same topology in the same frame. save_deformation stores vertices as [-z, x, y]; this undoes it.

  python tests/actionmesh_to_npz.py --am outputs/real_camel/actionmesh/deformations_vertices.npy \
      --anchor data/real_camel/actionmesh/anchor_rest.glb --out outputs/real_camel/actionmesh.npz
"""
import argparse

import numpy as np
import trimesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--am", required=True)
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    s = np.load(args.am).astype(np.float64)
    v = np.stack([s[..., 1], s[..., 2], -s[..., 0]], -1)
    rest = trimesh.load(args.anchor, file_type="glb", force="mesh", process=False).vertices
    if v.shape[1] != len(rest):
        raise SystemExit(f"vertex count {v.shape[1]} != anchor {len(rest)}")
    size = np.linalg.norm(rest.max(0) - rest.min(0))
    d0 = np.linalg.norm(v[0] - rest, axis=-1)
    print(f"{v.shape[0]} frames x {v.shape[1]} verts; frame 0 vs anchor: mean {d0.mean() / size * 100:.3f}%, "
          f"max {d0.max() / size * 100:.3f}% of size")
    np.savez(args.out, verts=v.astype(np.float32))


if __name__ == "__main__":
    main()

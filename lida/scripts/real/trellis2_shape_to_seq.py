"""Turn TRELLIS.2's raw frame-0 mesh (scripts/remote/trellis2_frame0_shape.py) into <seq>/shape.obj for prep_09b.

TRELLIS.2 works with Z up; prep_09b (like Hunyuan3D-2's output) expects Y up and only fits the yaw, so the mesh is
rotated -90 degrees about X (x, y, z) -> (x, z, -y). Small floating pieces are dropped (largest connected piece kept),
and the mesh is decimated to the same face count as the Hunyuan3D-2 camel (60000) so the rest of the flow sees a
comparable mesh. Also writes <seq>/shape_check.png (side, front, top views) to check the orientation by eye.

  .venv/bin/python scripts/real/trellis2_shape_to_seq.py --raw shape_trellis2_raw.obj --seq data/real_camel_trellis2
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--faces", type=int, default=60000)
    ap.add_argument("--meshlab_python", default="third_party/venvs/hunyuan3d/bin/python")
    args = ap.parse_args()
    seq = Path(args.seq)
    m = trimesh.load(args.raw, force="mesh", process=True)
    print(f"raw: {len(m.vertices)} vertices, {len(m.faces)} faces")
    m.vertices = m.vertices @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)  # (x,y,z)->(x,z,-y)
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        sizes = sorted((len(p.faces) for p in parts), reverse=True)
        print(f"{len(parts)} pieces, faces {sizes[:5]}; keeping the largest")
        m = max(parts, key=lambda p: len(p.faces))
    if len(m.faces) > args.faces:
        # pymeshlab's quadric edge collapse with topology preservation (what Hunyuan3D-2's FaceReducer uses) keeps a
        # closed surface closed; fast_simplification split it. pymeshlab lives in the Hunyuan3D venv.
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            m.export(f"{tmp}/in.obj")
            subprocess.run([args.meshlab_python, "-c", (
                "import pymeshlab; ms = pymeshlab.MeshSet(); ms.load_new_mesh(r'%s/in.obj'); "
                "ms.meshing_decimation_quadric_edge_collapse(targetfacenum=%d, preservetopology=True, "
                "preserveboundary=True, preservenormal=True, qualitythr=0.3, planarquadric=True); "
                "ms.save_current_mesh(r'%s/out.obj')") % (tmp, args.faces, tmp)], check=True)
            m = trimesh.load(f"{tmp}/out.obj", force="mesh", process=True)
    m.export(seq / "shape.obj")
    ext = m.bounds[1] - m.bounds[0]
    print(f"wrote {seq}/shape.obj: {len(m.vertices)} vertices, {len(m.faces)} faces, extent x/y/z {ext.round(3)}, "
          f"watertight {m.is_watertight}, euler {m.euler_number}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = m.vertices[np.random.default_rng(0).choice(len(m.vertices), min(20000, len(m.vertices)), replace=False)]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (i, j, t) in zip(axs, ((0, 1, "side (x right, y up)"), (2, 1, "front (z right, y up)"), (0, 2, "top (x, z)"))):
        ax.scatter(v[:, i], v[:, j], s=0.2, c="k")
        ax.set_aspect("equal")
        ax.set_title(t)
    fig.savefig(seq / "shape_check.png", dpi=100, bbox_inches="tight")


if __name__ == "__main__":
    main()

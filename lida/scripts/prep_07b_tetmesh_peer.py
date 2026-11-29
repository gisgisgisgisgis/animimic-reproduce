"""Tet mesh made the way the group repo's `physics.tetrahedralize` makes it, for scripts/stage2_peer_fem.py.

That repo welds the surface (trimesh process=True), decimates it to a 15,000-face proxy with quadric
decimation, and runs fTetWild with -l 0.05 (ideal edge length 5% of the bounding-box diagonal). pytetwild
wraps the same fTetWild, so edge_length_fac=0.05 with its default options matches that command.
Writes <seq>/tet_peer.npz (verts, tets); prep_07_tetmesh.py's tet.npz is left alone.

  .venv/bin/python scripts/prep_07b_tetmesh_peer.py --seq data/paper_cat
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.gltf_rig import RiggedGLB  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--proxy_faces", type=int, default=15000)
    ap.add_argument("--edge_length_fac", type=float, default=0.05)
    args = ap.parse_args()
    import pytetwild

    seq = Path(args.seq)
    mesh = RiggedGLB(seq / "rigged.glb").mesh()
    surface = trimesh.Trimesh(mesh.verts.numpy().astype(np.float64), mesh.faces.numpy(), process=True)
    proxy = surface.simplify_quadric_decimation(face_count=args.proxy_faces) if len(surface.faces) > args.proxy_faces else surface
    verts, tets = pytetwild.tetrahedralize(np.asarray(proxy.vertices, np.float64), np.asarray(proxy.faces, np.int32),
                                           edge_length_fac=args.edge_length_fac)
    np.savez(seq / "tet_peer.npz", verts=np.asarray(verts, np.float64), tets=np.asarray(tets, np.int64))
    print(f"{seq}: surface {len(surface.vertices)} welded vertices / {len(surface.faces)} faces -> proxy {len(proxy.faces)} faces "
          f"-> {len(verts)} nodes, {len(tets)} tets (tet.npz from prep_07 is unchanged)")


if __name__ == "__main__":
    main()

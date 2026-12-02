"""Clean a raw TRELLIS.2 mesh with the same CuMesh steps as TRELLIS.2's own exporter (o_voxel.postprocess.to_glb,
standard branch without remeshing): fill small holes, simplify, remove duplicate faces, repair non-manifold edges,
drop tiny pieces, fill holes again, simplify to the target, clean again, unify face orientations.
The raw decoder output has inner sheets, ~19k loose fragments and many small tunnels; this is what TRELLIS.2 itself
does before handing a mesh out.

  python trellis2_clean_mesh.py --raw shape_trellis2_raw.obj --out shape_trellis2_clean.obj --target 30000
(--target counts vertices, as in to_glb's decimation_target; 30000 vertices is about 60000 faces)
"""
import argparse

import numpy as np
import torch


def load_obj(path):
    v, f = [], []
    for line in open(path):
        if line.startswith("v "):
            v.append(line.split()[1:4])
        elif line.startswith("f "):
            f.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.asarray(v, np.float32), np.asarray(f, np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=30000)
    ap.add_argument("--remesh", type=int, default=0,
                    help="> 0: rebuild the surface by narrow-band dual contouring at this grid resolution first "
                         "(to_glb's remesh branch; TRELLIS.2 meshes live in the [-0.5, 0.5] cube)")
    args = ap.parse_args()
    import cumesh

    v, f = load_obj(args.raw)
    print(f"raw: {len(v)} vertices, {len(f)} faces", flush=True)
    mesh = cumesh.CuMesh()
    vt, ft = torch.from_numpy(v).cuda(), torch.from_numpy(f).cuda()
    mesh.init(vt, ft)
    mesh.fill_holes(max_hole_perimeter=3e-2)
    if args.remesh > 0:
        vt, ft = mesh.read()
        bvh = cumesh.cuBVH(vt, ft)
        band, res = 1, args.remesh
        mesh.init(*cumesh.remeshing.remesh_narrow_band_dc(
            vt, ft, center=torch.zeros(3, device="cuda"), scale=(res + 3 * band) / res, resolution=res, band=band,
            project_back=0.9, verbose=False, bvh=bvh))
        print(f"remeshed: {mesh.num_vertices} vertices, {mesh.num_faces} faces", flush=True)
    mesh.simplify(args.target * 3, verbose=False)
    for final in (False, True):
        mesh.remove_duplicate_faces()
        mesh.repair_non_manifold_edges()
        mesh.remove_small_connected_components(1e-5)
        mesh.fill_holes(max_hole_perimeter=3e-2)
        if not final:
            mesh.simplify(args.target, verbose=False)
    mesh.unify_face_orientations()
    v, f = mesh.read()
    v, f = v.cpu().numpy(), f.cpu().numpy()
    with open(args.out, "w") as fh:
        fh.writelines(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)
    print(f"wrote {args.out}: {len(v)} vertices, {len(f)} faces", flush=True)


if __name__ == "__main__":
    main()

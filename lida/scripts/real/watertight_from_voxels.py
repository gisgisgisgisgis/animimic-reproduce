"""Make a single closed outer surface from a messy mesh (TRELLIS.2's decoder output has inner sheets, loose pieces,
small tunnels and open edges; the rest of our flow wants one closed surface like Hunyuan3D-2 gives).

1. Sample the surface densely and mark the voxels it passes through (grid --res over the mesh's bounding cube).
2. Inside = voxels the outside cannot reach. --mode fill: close gaps of --close voxels, then flood-fill from the
   border (needs a nearly closed surface). --mode visibility (for surfaces with large holes): from every voxel,
   look along 26 directions; a voxel is inside if at most --escape of those rays leave the grid without crossing
   the surface. Inside the body only rays that happen to pass through a hole escape; outside voxels, even
   between the legs, escape along most directions.
3. Smooth the occupancy a little and take the 0.5 level set with marching cubes; keep the largest piece.
4. --project_back k (> 0): move every vertex that lies within k voxels of the original surface onto it (nearest of
   the dense surface samples), so the voxel smoothing does not round off hooves, ears and creases; vertices over
   holes (nothing within k voxels) stay where marching cubes put them.
Features thinner than about one voxel are lost; at --res 512 a voxel is 0.2% of the model size.

  .venv/bin/python scripts/real/watertight_from_voxels.py --mesh in.obj --out out.obj --res 512
"""
import argparse

import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--close", type=int, default=1)
    ap.add_argument("--sigma", type=float, default=0.6)
    ap.add_argument("--samples", type=int, default=8_000_000)
    ap.add_argument("--mode", choices=["fill", "visibility"], default="fill")
    ap.add_argument("--escape", type=int, default=3)
    ap.add_argument("--project_back", type=float, default=0.0)
    args = ap.parse_args()
    m = trimesh.load(args.mesh, force="mesh", process=False)
    lo, hi = m.bounds
    size = float((hi - lo).max())
    pad = 4
    h = size / (args.res - 2 * pad)
    origin = (lo + hi) / 2 - h * args.res / 2
    pts, _ = trimesh.sample.sample_surface(m, args.samples, seed=0)
    idx = np.clip(np.floor((pts - origin) / h).astype(int), 0, args.res - 1)
    occ = np.zeros((args.res,) * 3, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    shell = occ.sum()
    if args.mode == "fill":
        if args.close > 0:
            occ = ndimage.binary_closing(occ, iterations=args.close)
        solid = ndimage.binary_fill_holes(occ)
    else:
        wall = ndimage.binary_dilation(occ)  # 3 voxels thick, so diagonal rays cannot slip through
        free = ~wall
        esc = np.zeros(occ.shape, np.uint8)
        dirs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
        for d in dirs:
            ax = next(i for i in range(3) if d[i] != 0)  # sweep along the first axis the ray moves in
            other = [i for i in range(3) if i != ax]
            fr = np.moveaxis(free, ax, 0)
            out = np.zeros_like(fr)
            order = range(fr.shape[0] - 1, -1, -1) if d[ax] > 0 else range(fr.shape[0])
            prev = None
            for k in order:
                if prev is None:
                    reach = np.ones(fr.shape[1:], bool)
                else:
                    reach = np.zeros(fr.shape[1:], bool)
                    s0, s1 = d[other[0]], d[other[1]]
                    src = prev[max(s0, 0):fr.shape[1] + min(s0, 0), max(s1, 0):fr.shape[2] + min(s1, 0)]
                    reach[max(-s0, 0):fr.shape[1] + min(-s0, 0), max(-s1, 0):fr.shape[2] + min(-s1, 0)] = src
                    # rays leaving through the side faces of the grid also escape
                    if s0: reach[(-1 if s0 > 0 else 0), :] = True
                    if s1: reach[:, (-1 if s1 > 0 else 0)] = True
                out[k] = fr[k] & reach
                prev = out[k]
            esc += np.moveaxis(out, 0, ax)
        solid = (esc <= args.escape) & free | wall
        solid = ndimage.binary_opening(solid)  # drop one-voxel whiskers
        lab, n = ndimage.label(solid)
        if n > 1:
            sizes = ndimage.sum(solid, lab, range(1, n + 1))
            solid = lab == (1 + int(np.argmax(sizes)))
        solid = ndimage.binary_fill_holes(solid)
        solid = ndimage.binary_erosion(solid)  # undo the wall dilation
        print(f"escape counts inside the wall-free space: " + ", ".join(
            f"{t}:{int(((esc == t) & free).sum())}" for t in (0, 1, 2, 3, 4, 8, 13, 26)))
    print(f"surface voxels {shell}, solid voxels {solid.sum()} ({solid.sum() / shell:.1f}x the shell: "
          f"well above 1 means the inside was filled)")
    field = ndimage.gaussian_filter(solid.astype(np.float32), args.sigma)
    v, f, _, _ = measure.marching_cubes(field, 0.5)
    v = v * h + origin
    out = trimesh.Trimesh(v, f[:, ::-1], process=True)  # skimage winds faces inward for this field
    parts = out.split(only_watertight=False)
    if len(parts) > 1:
        out = max(parts, key=lambda p: len(p.faces))
    if out.volume < 0:
        out.invert()
    if args.project_back > 0:
        from scipy.spatial import cKDTree
        d, i = cKDTree(pts).query(out.vertices, distance_upper_bound=args.project_back * h)
        near = np.isfinite(d)
        v = out.vertices.copy()
        v[near] = pts[i[near]]
        out = trimesh.Trimesh(v, out.faces, process=False)
        print(f"projected {near.mean():.1%} of the vertices back onto the original surface "
              f"(median move {np.median(d[near]) / h:.2f} voxels)")
    print(f"{len(parts)} pieces; kept {len(out.vertices)} vertices, {len(out.faces)} faces, watertight "
          f"{out.is_watertight}, euler {out.euler_number}, volume {out.volume:.4f}")
    out.export(args.out)


if __name__ == "__main__":
    main()

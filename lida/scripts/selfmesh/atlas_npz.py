"""Split a fitted self-built mesh along the baked texture's UV seams so rigged.glb can carry the baked texture
(run_animamimic.py renders rigged.glb's own texture). Atlas vertex k = rigged vertex src_idx[k]; positions, tags and
skin weights are copied from the fitted npz (matched by position).
  python scripts/selfmesh/atlas_npz.py --seq data/paper_dog_selfmesh --npz outputs/selfmesh/puppy_fitted.npz \
      --out outputs/selfmesh/puppy_atlas.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from animamimic.gltf_rig import RiggedGLB  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seq", required=True)
ap.add_argument("--npz", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
seq = Path(a.seq)
d = dict(np.load(a.npz))
glb = RiggedGLB(str(seq / "rigged.glb"))
dist, near = cKDTree(d["verts"]).query(glb.verts)
assert dist.max() < 1e-4, dist.max()
z = np.load(seq / "texture_baked.npz")
m = near[z["src_idx"]]
out = {k: v for k, v in d.items() if k not in ("verts", "faces", "tags", "W", "model_verts")}
out.update(verts=d["verts"][m], faces=z["faces"], tags=d["tags"][m], W=d["W"][m], model_verts=d["model_verts"][m],
           uv=z["uv"])
np.savez(a.out, **out)
print(f"{len(m)} atlas vertices from {len(d['verts'])}, {len(z['faces'])} faces")

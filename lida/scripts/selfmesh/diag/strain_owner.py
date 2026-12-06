"""Which joints own the most-stretched edges of a Stage 1 result: for every frame, the top 1% edges by relative
length change, counted by the dominant skin joint of their first vertex.
  .venv/bin/python strain_owner.py <seq> <result.npz> [skin_smooth]"""
import sys
from collections import Counter
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.cwd()))
from animamimic.gltf_rig import RiggedGLB
from animamimic.sequence import load_sequence
seq, res = sys.argv[1], sys.argv[2]
ss = int(sys.argv[3]) if len(sys.argv) > 3 else 0
s = load_sequence(seq, torch.device("cpu"), 128, ss)
glb = RiggedGLB(str(Path(seq) / "rigged.glb"))
jn = [glb.g.nodes[n].name for n in glb.joint_nodes]
V0, F = s.mesh.verts.numpy(), s.mesh.faces.numpy()
E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
L0 = np.linalg.norm(V0[E[:, 0]] - V0[E[:, 1]], axis=1)
keep = L0 > 1e-6
E, L0 = E[keep], L0[keep]
dom = s.rig.skin_idx.numpy()[np.arange(len(V0)), s.rig.skin_w.numpy().argmax(1)]
V = np.load(res)["verts"]
c, p99 = Counter(), []
for f in range(len(V)):
    st = np.abs(np.linalg.norm(V[f][E[:, 0]] - V[f][E[:, 1]], axis=1) / L0 - 1)
    p99.append(np.percentile(st, 99))
    top = np.argsort(st)[-len(st) // 100:]
    c.update(jn[j] for j in dom[E[top, 0]])
tot = sum(c.values())
print(f"{Path(res).parent.name}: p99 strain mean over frames {100 * np.mean(p99):.1f}%")
print("  top-1% edges by joint:", ", ".join(f"{k} {100 * v / tot:.0f}%" for k, v in c.most_common(8)))

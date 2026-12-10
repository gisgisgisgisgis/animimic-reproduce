"""Rhino, every method: mesh scores (mesh_score.py), leg checks and the S1+ARAP video scores, mean of seeds 0 and 1.
Leg checks (legs found from each rig's own chains; nearer of each pair = left):
  ahead_hind / ahead_front   share of frames 10-31 / 23-31 in which the right foot is ahead of (left in the image of) the left one
  near_err                   px (384) between the lower left legs and their own tracks, frames 16-31"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.sequence import load_sequence  # noqa: E402
from far_legs import dominant_joint  # noqa: E402
from mesh_score import Clip, load_masks, score  # noqa: E402

M = {"t2": "data/davis_t2_rhino", "t2mf": "data/davis_t2mf_rhino", "bon": "data/davis_bon_rhino", "ref": "data/davis_ref_rhino_s%d",
     "ref2": "data/davis_ref2_rhino_s%d", "legs": "data/davis_legs_rhino_s%d"}
d = torch.device("cuda")
clip, masks, res = Clip(d), load_masks("data/davis_bon_rhino"), {}


def legs(q):
    par, J, V = list(q.rig.parents), q.rig.joints.cpu(), q.mesh.verts.cpu()
    kids = [[k for k in range(len(par)) if par[k] == j] for j in range(len(par))]
    y0, h = V[:, 1].min(), V[:, 1].max() - V[:, 1].min()
    out = []
    for leaf in range(len(par)):
        c = [leaf]
        while not kids[leaf] and par[c[-1]] >= 0 and len(kids[par[c[-1]]]) == 1:
            c.append(par[c[-1]])
        if not kids[leaf] and len(c) >= 3 and (J[c, 1].min() - y0) / h < 0.30:
            xy, z = q.camera.project(J[c][None].float().to(d))
            out.append((float(xy[0, :, 0].mean()), float(z.reshape(-1).mean()), c[::-1]))
    return sorted(out)


for name, pat in M.items():
    rows = []
    for s in (0, 1):
        seq = pat % s if "%" in pat else pat
        m = json.load(open(f"outputs/davis/compare_{name}_s1arap/rhino_seed{s}.json"))
        r = dict(m.get("methods", m)["S1+ARAP"])
        g = RiggedGLB(f"{seq}/rigged.glb").mesh()
        own = json.load(open("data/davis_bon_rhino/pick.json"))["frame"] if name not in ("t2", "t2mf") else 0
        r.update({k: v for k, v in score(trimesh.Trimesh(g.verts.numpy(), g.faces.numpy(), process=True), "rhino", own, masks, clip, d)[0].items()
                  if isinstance(v, (int, float))})
        q = load_sequence(seq, d, 384, 0)
        L = legs(q)
        if s == 0:
            print(name, "legs (px x, z, chain):", [(round(x), round(z, 2), c) for x, z, c in L], flush=True)
        if len(L) == 4:
            dom, tr = dominant_joint(q.rig), q.tracks
            V = torch.from_numpy(np.load(f"outputs/davis/runs_{name}/rhino/seed{s}/stage1_arap.npz")["verts"]).to(d)
            xy = q.camera.project(V)[0]
            f = q.mesh.faces[tr.face]
            e = (q.camera.project((V[:, f] * tr.bary[None, ..., None]).sum(2))[0] - tr.xy).norm(dim=-1)
            err = []
            for pair, key, t0 in ((L[:2], "front", 23), (L[2:], "hind", 10)):
                near, far = sorted(pair, key=lambda p: p[1])
                x = [xy[:, torch.isin(dom, torch.tensor(p[2][-2:], device=d)), 0].mean(1) for p in (near, far)]
                gap = x[0] - x[1]
                r[f"ahead_{key}"], r[f"gap30_{key}"] = float((gap[t0:] > 0).float().mean()), float(gap[30])
                on = torch.isin(dom[f[:, 0]], torch.tensor(near[2], device=d))
                y = tr.xy[tr.ref, :, 1]
                on &= y > (y[on].min() + y[on].max()) / 2
                err.append(float(e[16:, on][tr.visible[16:, on]].mean()))
                r[f"near_err_{key}"] = err[-1]
        rows.append(r)
    res[name] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
    print(name, res[name], flush=True)
json.dump(res, open("outputs/davis/variants_legs/rhino_table.json", "w"), indent=1)

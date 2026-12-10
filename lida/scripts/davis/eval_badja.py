"""PCK-T against BADJA keypoints (Biggs et al. 2018) for the DAVIS clips that have them (bear, cows).

For every pair of annotated frames (a, b) in the clip: each keypoint visible in a is lifted onto the front-most surface of
the method's mesh in frame a, carried to frame b by the method's own motion, and counted correct if it lands within
0.2 * sqrt(mask area of b) of the annotation in b (LASR / S3O protocol). Also:
  legs     the 12 leg keypoints only;  paws  the 4 lowest ones
  swap     share of paw transfers that land nearer the paw on the other side (left/right confusion)

  python scripts/davis/eval_badja.py bear outputs/davis/badja_bear.json   [method=seq:run_dir ...]
"""
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from animamimic.losses import lift_query_points  # noqa: E402
from animamimic.sequence import load_sequence  # noqa: E402

BADJA = Path("/home/kai1115/code/third_party_data/BADJA/joint_annotations")
LEGS = [8, 9, 10, 12, 13, 14, 18, 19, 20, 22, 23, 24]
PAWS = {10: 14, 14: 10, 20: 24, 24: 20}  # right/left front, right/left hind: each paw and its other-side twin
FULL_H = 1080


def methods(a):
    out = {}
    for name, seq, run in (("單格", f"data/davis_t2_{a}", "runs_t2"), ("32格平均", f"data/davis_t2mf_{a}", "runs_t2mf"),
                           ("32格串接", f"data/davis_t2mfc_{a}", "runs_t2mfc"), ("挑最好", f"data/davis_bon_{a}", "runs_bon"),
                           ("只修動作", f"data/davis_bon_{a}", "runs_pose"), ("修形狀v2", f"data/davis_ref2_{a}_s{{s}}", "runs_ref2"),
                           ("腿修正自動", f"data/davis_limbs_{a}_s{{s}}", "runs_limbs"), ("全格挑選", f"data/davis_af_{a}", "runs_af")):
        for s in (0, 1):
            p = Path(f"outputs/davis/{run}/{a}/seed{s}/stage1_arap.npz")
            if p.exists():
                out.setdefault(name, []).append((seq.format(s=s), p))
    return out


def annotations(a, crop):
    d = json.load(open(BADJA / f"{a}.json"))
    frame_of = {f: i for i, f in enumerate(crop["davis_frames"])}
    k = 480 / FULL_H
    out = {}
    for e in d:
        f = int(Path(e["image_path"]).stem)
        if f in frame_of:
            ij = np.array(e["joints"], float) * k
            xy = np.stack([ij[:, 1] - crop["crop_left"], ij[:, 0] - crop["crop_top"]], 1) * 384 / crop["side"]
            out[frame_of[f]] = (xy, np.array(e["visibility"], bool))
    return out


@torch.no_grad()
def score(seq, verts_path, ann, dev):
    q = load_sequence(seq, dev, 384, 0)
    V = torch.from_numpy(np.load(verts_path)["verts"]).to(dev)
    area = (q.mask > 0.5).sum((1, 2)).float().cpu().numpy()
    hit = {"all": [], "legs": [], "paws": [], "swap": [], "all.1": [], "legs.1": [], "paws.1": [], "legs_px": [], "miss": 0}
    for a, b in permutations(sorted(ann), 2):
        xa, va = ann[a]
        xb, vb = ann[b]
        js = [j for j in range(len(va)) if va[j] and vb[j]]
        if not js:
            continue
        Q = torch.tensor(xa[js], dtype=torch.float32, device=dev)
        keep, fk, bk = lift_query_points(V[a], q.mesh.faces, q.camera, Q)
        face = torch.zeros(len(js), dtype=torch.long, device=dev)
        bary = torch.zeros(len(js), 3, device=dev)
        face[keep], bary[keep] = fk, bk
        if not keep.all():  # keypoint just off the mesh outline: snap to the nearest projected vertex
            p = q.camera.project(V[a][None])[0][0]
            near = torch.cdist(Q[~keep], p).argmin(1)
            for i, v in zip(torch.nonzero(~keep)[:, 0], near):
                f = torch.nonzero((q.mesh.faces == v).any(1))[0, 0]
                face[i] = f
                bary[i] = (q.mesh.faces[f] == v).float()
            hit["miss"] += int((~keep).sum())
        P = (V[b][q.mesh.faces[face]] * bary[..., None]).sum(1)
        pb = q.camera.project(P[None])[0][0].cpu().numpy()
        d = np.linalg.norm(pb - xb[js], axis=1)
        ok = d < 0.2 * np.sqrt(area[b])
        ok1 = d < 0.1 * np.sqrt(area[b])
        for j, o, o1, x, e in zip(js, ok, ok1, pb, d):
            hit["all"].append(o)
            hit["all.1"].append(o1)
            if j in LEGS:
                hit["legs"].append(o)
                hit["legs.1"].append(o1)
                hit["legs_px"].append(e)
            if j in PAWS and vb[PAWS[j]]:
                hit["paws"].append(o)
                hit["paws.1"].append(o1)
                hit["swap"].append(np.linalg.norm(x - xb[PAWS[j]]) < np.linalg.norm(x - xb[j]))
    return ({k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in hit.items()}
            | {"n": len(hit["all"]), "thr_px": float(0.2 * np.sqrt(area).mean())})


def main():
    a, out = sys.argv[1], sys.argv[2]
    dev = torch.device("cuda")
    crop = json.load(open(f"data/davis_bon_{a}/davis_crop.json"))
    ann = annotations(a, crop)
    print(a, "annotated frames in the clip:", sorted(ann))
    res = {}
    for name, runs in methods(a).items():
        r = [score(seq, p, ann, dev) for seq, p in runs]
        res[name] = {k: round(float(np.mean([x[k] for x in r])), 4) for k in r[0]} | {"seeds": len(r)}
        print(f"  {name:8s}", res[name], flush=True)
    json.dump({"frames": sorted(ann), "results": res}, open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

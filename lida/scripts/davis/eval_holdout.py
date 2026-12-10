"""Evaluation that needs no keypoint labels, for every animal (BADJA covers only bear and cows).

  held-out tracks  the fits ran with ANIMAMIMIC_HOLDOUT=0.2 (scripts/davis/step_holdout.sh): 20% of the CoWTracker tracks,
                   in whole 24 px blocks, were never seen. Each hidden track is lifted onto the rest mesh in the reference
                   frame, carried by the fitted motion and compared with the tracker in every frame it is visible:
                   px error (384 px frame), PCK at 0.1 * sqrt(mask area), and per leg (legs from limb_pose.find_limbs).
                   The tracks the fit did see are scored the same way for comparison.
  foot skate       per leg, horizontal motion of the foot (lowest 30% of the vertices of its last two joints) between
                   consecutive frames in which it is within 2% of the mesh height of its lowest point: % of mesh size.
  stretch, jitter  as compare.py.

  python scripts/davis/eval_holdout.py --root outputs/davis/holdout --out outputs/davis/holdout/eval.json
  python scripts/davis/eval_holdout.py --root outputs/davis --out outputs/davis/eval_surface.json   (runs that saw every track)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/davis")]
from animamimic.sequence import holdout_tracks, load_sequence  # noqa: E402
from animamimic.losses import lift_query_points  # noqa: E402
from compare import surface_stats  # noqa: E402
from far_legs import dominant_joint  # noqa: E402
from limb_pose import find_limbs, reliability  # noqa: E402

METHODS = {"挑最好": ("runs_bon", "data/davis_bon_{a}"), "只修動作": ("runs_pose", "data/davis_bon_{a}"),
           "修形狀v2": ("runs_ref2", "data/davis_{ho}ref2_{a}_s{s}"), "腿修正自動": ("runs_limbs", "data/davis_{ho}limbs_{a}_s{s}")}


def foot_skate(V, verts_rest, dom, limbs):
    h = float(np.ptp(verts_rest[:, 1]))
    size = float(np.ptp(verts_rest, 0).max())
    out = []
    for c in limbs:
        idx = np.nonzero(np.isin(dom, c[-2:]))[0]
        if len(idx) < 10:
            continue
        idx = idx[verts_rest[idx, 1] <= np.quantile(verts_rest[idx, 1], 0.3)]
        p = V[:, idx].mean(1)  # (T, 3)
        down = p[:, 1] < p[:, 1].min() + 0.02 * h
        both = down[1:] & down[:-1]
        if both.any():
            step = np.linalg.norm((p[1:] - p[:-1])[:, [0, 2]], axis=1)
            out.append(float(step[both].mean() / size * 100))
    return float(np.mean(out)) if out else float("nan")


@torch.no_grad()
def evaluate(seq_dir, run, dev, frac, ok=None):
    os.environ.pop("ANIMAMIMIC_HOLDOUT", None)
    q = load_sequence(seq_dir, dev, 384, 0)
    tr = np.load(Path(seq_dir) / "tracks.npz")
    ref = int(tr["ref"]) if "ref" in tr else 0
    src = json.load(open(Path(seq_dir) / "camera.json"))["image_size"]
    xy = torch.from_numpy(tr["xy"]).float().to(dev) * 384 / src
    vis = torch.from_numpy(tr["visible"]).bool().to(dev)
    hidden = torch.from_numpy(holdout_tracks(tr["xy"][ref], src, frac)).to(dev)
    keep, face, bary = lift_query_points(q.mesh.verts, q.mesh.faces, q.camera, xy[ref])
    xy, vis, hidden = xy[:, keep], vis[:, keep], hidden[keep]
    V = torch.from_numpy(np.load(run)["verts"]).to(dev)
    f = q.mesh.faces[face]
    P = (V[:, f] * bary[None, ..., None]).sum(2)
    err = (q.camera.project(P)[0] - xy).norm(dim=-1)  # (T, N)
    vis[ref] = False
    thr = 0.1 * (q.mask > 0.5).sum((1, 2)).float().sqrt()[:, None]
    dom = dominant_joint(q.rig)
    limbs = find_limbs(q)
    leg = torch.full((len(face),), -1, device=dev)
    for i, c in enumerate(limbs):
        leg[torch.isin(dom[f[:, 0]], torch.tensor(c[1:], device=dev))] = i
    r = {}
    for name, sel in (("hidden", hidden), ("seen", ~hidden)):
        m = vis & sel[None]
        r[f"{name}_px"] = float(err[m].mean())
        r[f"{name}_pck"] = float((err < thr)[m].float().mean())
        legs = [float(err[vis & (sel & (leg == i))[None]].mean()) for i in range(len(limbs))
                if (vis & (sel & (leg == i))[None]).sum() > 20]
        r[f"{name}_legs_px"] = float(np.mean(legs)) if legs else float("nan")
        r[f"{name}_worstleg_px"] = float(np.max(legs)) if legs else float("nan")
        if ok is not None:  # legs only in the frames where their tracks can be trusted (same frames for every method)
            okt = torch.from_numpy(ok).to(dev)
            rel = [float(err[vis & (sel & (leg == i))[None] & okt[i][:, None]].mean()) for i in range(len(limbs))
                   if (vis & (sel & (leg == i))[None] & okt[i][:, None]).sum() > 20]
            r[f"{name}_legs_rel_px"] = float(np.mean(rel)) if rel else float("nan")
            r[f"{name}_worstleg_rel_px"] = float(np.max(rel)) if rel else float("nan")
    Vn = V.cpu().numpy()
    r["skate_pct"] = foot_skate(Vn, q.mesh.verts.cpu().numpy(), dom.cpu().numpy(), limbs)
    r.update(surface_stats(q.mesh.verts.cpu(), q.mesh.faces.cpu(), V.cpu()))
    r["legs"] = len(limbs)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/davis/holdout")
    ap.add_argument("--out", required=True)
    ap.add_argument("--animals", default="rhino,elephant,cows,bear")
    ap.add_argument("--frac", type=float, default=0.2)
    args = ap.parse_args()
    ho = "ho_" if "holdout" in args.root else ""
    dev = torch.device("cuda")
    res = {}
    for a in args.animals.split(","):
        os.environ.pop("ANIMAMIMIC_HOLDOUT", None)
        qb = load_sequence(f"data/davis_bon_{a}", dev, 384, 0)
        ok = reliability(qb, find_limbs(qb), dominant_joint(qb.rig))[0]
        print(a, "reliable leg-frames:", ok.mean().round(3), flush=True)
        for name, (runs, seq) in METHODS.items():
            rows = []
            for s in (0, 1):
                run = Path(args.root) / runs / a / f"seed{s}" / "stage1_arap.npz"
                sd = seq.format(a=a, s=s, ho=ho)
                if run.exists() and Path(sd).exists():
                    rows.append(evaluate(sd, run, dev, args.frac, ok))
            if rows:
                res.setdefault(a, {})[name] = {k: round(float(np.nanmean([x[k] for x in rows])), 4) for k in rows[0]} | {"seeds": len(rows)}
                print(a, name, res[a][name], flush=True)
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

"""The whole loop on one video: fit -> persistent residual -> grow one joint on the worst patch -> refit -> ... until no
patch is left, a patch does not move like one rigid part, or a new joint does not at least halve its patch's residual.

    .venv/bin/python grow_from_residual/loop.py --seq data/<seq> --rig <unirig>/rigged.glb --tracks tracks --out outputs/grow/<name>

--out gets step0.pt (the rig as it came), step1.pt, ... (after each joint; dict with the Model `M` and its fit `f`) and
loop.json (residuals of every step). With --hand_rig the residual is also given for the lower jaw and the upper muzzle; if
the sequence has gt.npz (test video), so is the distance from the true 3D surface.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from grow import grow
from mouth import Mouth
from patches import PX, patches, persistent
from resfit import Data, fit, pose_all


def arguments(doc):
    a = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--seq", type=Path, required=True, help="folder with camera.json, depth.npz and the tracks")
    a.add_argument("--rig", type=Path, required=True, help="mesh + skeleton to start from (rigged.glb)")
    a.add_argument("--tracks", default="tracks", help="name of the tracks file in --seq, without .npz")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--hand_rig", type=Path, help="hand-made rig of the same mesh with joints `jaw` and `head`; only for reporting")
    return a


def scores(D, M, f, mouth=None, truth=None):
    """Mean residual (px) and, with the truth, mean 3D distance (% of the body length)."""
    res = f["res"]
    out = dict(joints=len(M.parents), mean=float(np.nanmean(res)), points_over=int((persistent(res) >= PX).sum()))
    if mouth is not None:
        l, u = mouth.lower_pts, mouth.upper_pts
        out |= {k: float(np.nanmean(res[:, s])) for k, s in (("lower", l), ("upper", u), ("rest", ~l & ~u))}
    if truth is not None:
        e = np.linalg.norm(pose_all(D, M, f) - truth, axis=-1) * 100
        out |= dict(err3d=float(e.mean()), err3d_lower=float(e[:, mouth.lower].mean()), err3d_upper=float(e[:, mouth.upper].mean()))
    return out


def true_surface(seq, mouth):
    """(T, V, 3) of the test video, in the vertex order of D (gt.npz follows the hand-made rig)."""
    return np.load(seq / "gt.npz")["verts"][:, mouth.index] if mouth is not None and (seq / "gt.npz").exists() else None


def rounded(d):
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in d.items()}


def main():
    p = arguments(__doc__)
    p.add_argument("--max_joints", type=int, default=4)
    p.add_argument("--no_slide", action="store_true", help="leave the joint where the motions put it, even outside the body")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    D = Data(a.seq, a.rig, a.tracks)
    mouth = Mouth(D, a.hand_rig) if a.hand_rig else None
    truth, log = true_surface(a.seq, mouth), []

    def keep(step, M, f, **more):
        torch.save(dict(M=M, f=f), a.out / f"step{len(log)}.pt")
        log.append(dict(step=step) | scores(D, M, f, mouth, truth) | more)
        print(rounded(log[-1]), flush=True)
        (a.out / "loop.json").write_text(json.dumps(log, indent=1))

    M = D.model()
    f = fit(D, M, 1200)
    keep("rig as it came", M, f)
    for n in range(1, a.max_joints + 1):
        p, found = patches(D, f["res"])
        if not found:
            print("no persistent patch left, stop")
            break
        S = found[0]
        out = grow(D, M, f, S, name=f"res{n}", slide=not a.no_slide)
        if out is None:
            print(f"the patch of {len(S)} points ({p[S].mean():.1f} px) does not move like one rigid part, stop")
            break
        M2, f2, info = out
        before, after = float(p[S].mean()), float(persistent(f2["res"])[S].mean())
        if after > 0.5 * before:
            print(f"a joint on the patch of {len(S)} points only took it from {before:.1f} to {after:.1f} px: not kept, stop")
            break
        M, f, m = M2, f2, info["m"]
        more = dict(patch=len(S), patch_before=before, patch_after=after, parent=info["parent"], joint=np.round(info["pivot"], 3).tolist(),
                    axis=np.round(info["axis"], 3).tolist(), how=info["how"], max_turn=float(info["angle"].max()), skin=int((m > 0.5).sum()))
        if mouth is not None:
            more |= dict(covers_lower=float(m[mouth.lower].mean()), covers_upper=float(m[mouth.upper].mean()))
        keep(f"+ joint {n}", M, f, **more)


if __name__ == "__main__":
    main()

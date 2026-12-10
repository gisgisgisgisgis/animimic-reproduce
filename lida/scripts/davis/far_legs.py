"""Find where the far legs are after they pass behind the near ones.

Tracks start on one frame. When a far leg passes behind a near leg its tracks are lost for good, and the mask loss cannot
carry the leg across (hidden behind the near leg it is already "inside" the mask). So search instead of descending:
for every frame try a grid of swing angles for hip, knee and ankle (hinges about the body's lateral axis), score each by the
video-mask pixels that only this leg can explain minus the pixels where it would stick out, and pick the sequence of
angles with the best total score and smooth motion (Viterbi). Frames where the leg is hidden are bridged by the motion term.

  python scripts/davis/far_legs.py --seq data/davis_ref2_rhino_s0 --run outputs/davis/runs_ref2/rhino/seed0 --animal rhino --out ...
"""
import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "davis"))
from animamimic.legs import hinge_about  # noqa: E402
from animamimic.render import RasterRenderer, render_in_chunks  # noqa: E402
from animamimic.rig import forward_kinematics, linear_blend_skinning, matrix_to_rotation_6d  # noqa: E402

# joint chains hip -> foot of the legs on the far side, from the UniRig skeleton of data/davis_bon_<animal>
FAR_LEGS = {"rhino": {"hind": [22, 23, 24, 25, 26], "front": [12, 13, 14, 15, 16]}}
NEAR_LEGS = {"rhino": {"hind": [17, 18, 19, 20, 21], "front": [7, 8, 9, 10, 11]}}
HIP, KNEE, ANKLE = np.arange(-56, 57, 7), np.arange(-48, 49, 12), np.arange(-45, 46, 15)


def dominant_joint(rig):
    W = torch.zeros(len(rig.skin_idx), rig.num_joints, device=rig.skin_w.device).scatter_add_(1, rig.skin_idx, rig.skin_w)
    return W.argmax(1)


def lose_tracks(tr, faces, dom, chain, ref):
    """Once over half of a far leg's tracks are lost, the rest are on something else: drop them from there on."""
    on = torch.isin(dom[faces[tr.face][:, 0]], torch.tensor(chain[1:], device=dom.device))
    vis, cut = tr.visible, None
    n0 = vis[ref, on].sum()
    for k in range(ref, len(vis)):
        if vis[k, on].sum() < 0.5 * n0:
            cut = k
            break
    if cut is not None:
        vis[cut:, on] = False
    return int(on.sum()), cut


def splat(xy, n, scale):
    """(B, V, 2) pixel positions -> (B, m, m) filled silhouettes at 1/scale resolution."""
    m = n // scale
    p = (xy / scale).long().clamp(0, m - 1)
    img = torch.zeros(len(xy), m * m, device=xy.device)
    img.scatter_(1, p[..., 1] * m + p[..., 0], 1.0)
    img = img.view(-1, 1, m, m)
    return (-F.max_pool2d(-F.max_pool2d(img, 3, 1, 1), 3, 1, 1))[:, 0]


@torch.no_grad()
def search(seq, rest, r6d, t, chains, care, motion=0.004, scale=2, log=print):
    """Returns r6d with the far legs' local rotations replaced, and the angles per leg (T, 3)."""
    rig, cam, n, T = seq.rig, seq.camera, seq.camera.image_size, len(r6d)
    dev = r6d.device
    dom = dominant_joint(rig)
    axis = cam.R[:, 2].clone()
    axis[1] = 0.0
    axis = axis / axis.norm()
    combos = torch.tensor(list(itertools.product(HIP, KNEE, ANKLE)), dtype=torch.float32, device=dev)
    rot = matrix_to_rotation_6d(hinge_about(axis, combos * math.pi / 180))  # (C, 3, 6)
    eye = matrix_to_rotation_6d(torch.eye(3, device=dev))
    far = torch.isin(dom, torch.tensor(sum(chains.values(), []), device=dev))
    A = forward_kinematics(rig, r6d, t)
    V = linear_blend_skinning(rig, rest, *A)
    # silhouette of everything except the far legs
    mesh = seq.mesh
    keep = mesh.faces[~far[mesh.faces].all(1)]
    body = render_in_chunks(RasterRenderer(type(mesh)(mesh.verts, keep, mesh.uv, mesh.texture), cam, dev, sigma=1e-6), V)[1]
    half = lambda x: F.avg_pool2d(x.float()[:, None], scale)[:, 0] > 0.5  # noqa: E731
    body, mask, ok = half(body > 0.5), half(seq.mask > 0.5), half(care)
    # 1-px mismatch along the body outline is not evidence for a leg
    near_body = F.max_pool2d(body.float()[:, None], 5, 1, 2)[:, 0] > 0.5
    want, bad = (mask & ~near_body).float(), (~mask & ~body & ok).float()
    out, angles = r6d.clone(), {}
    for name, chain in chains.items():
        sel = torch.isin(dom, torch.tensor(chain, device=dev))
        sub = type(rig)(rig.joints, rig.parents, rig.skin_idx[sel], rig.skin_w[sel])
        on = torch.isin(dom[mesh.faces[seq.tracks.face][:, 0]], torch.tensor(chain, device=dev))
        score = torch.zeros(T, len(combos), device=dev)
        for k in range(T):
            for s in range(0, len(combos), 128):
                c = rot[s:s + 128]
                q = r6d[k][None].repeat(len(c), 1, 1)
                q[:, chain[:3]] = c
                q[:, chain[3:]] = eye
                tt = t[k][None].repeat(len(c), 1, 1)
                tt[:, chain] = 0.0
                leg = splat(cam.project(linear_blend_skinning(sub, rest[sel], *forward_kinematics(rig, q, tt)))[0], n, scale)
                score[k, s:s + 128] = (leg * want[k]).sum((1, 2)) - (leg * bad[k]).sum((1, 2))
                v = seq.tracks.visible[k] & on  # while the leg is still tracked, the tracks say where it is
                if v.sum() >= 5:
                    f = mesh.faces[seq.tracks.face[v]]
                    ts = type(rig)(rig.joints, rig.parents, rig.skin_idx[f.reshape(-1)], rig.skin_w[f.reshape(-1)])
                    p = linear_blend_skinning(ts, rest[f.reshape(-1)], *forward_kinematics(rig, q, tt)).view(len(c), -1, 3, 3)
                    p = cam.project((p * seq.tracks.bary[v][None, ..., None]).sum(2))[0]
                    score[k, s:s + 128] -= 30 * (p - seq.tracks.xy[k, v]).norm(dim=-1).mean(1)
        # small preference for an unbent leg, then the best smooth path
        score = score - 0.0015 * combos[:, 1:].pow(2).sum(1) * 0.1
        step = motion * 10 * (combos[:, None] - combos[None]).pow(2).sum(-1)
        best, back = score[0], []
        for k in range(1, T):
            m, i = (best[None] - step).max(1)
            back.append(i)
            best = m + score[k]
        path = [int(best.argmax())]
        for i in reversed(back):
            path.append(int(i[path[-1]]))
        path = path[::-1]
        a = combos[path]
        # 3-frame smoothing removes the grid steps
        a = F.avg_pool1d(F.pad(a.T[None], (1, 1), mode="replicate"), 3, 1)[0].T
        angles[name] = a.cpu().numpy()
        out[:, chain[:3]] = matrix_to_rotation_6d(hinge_about(axis, a * math.pi / 180))
        out[:, chain[3:]] = eye
        log(f"{name}: hip {a[:, 0].round().int().tolist()}\n  knee {a[:, 1].round().int().tolist()}\n  ankle {a[:, 2].round().int().tolist()}")
    return out, angles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--animal", required=True)
    ap.add_argument("--out", required=True, help="folder for stage1.npz with the far legs placed")
    ap.add_argument("--motion", type=float, default=0.004)
    args = ap.parse_args()
    from animamimic.sequence import load_sequence
    from refine_shape import occluder
    dev = torch.device("cuda")
    seq = load_sequence(args.seq, dev, 384, 30)
    s1 = dict(np.load(Path(args.run) / "stage1.npz"))
    r6d, t = torch.from_numpy(s1["r6d"]).to(dev), torch.from_numpy(s1["t"]).to(dev)
    chains = FAR_LEGS[args.animal]
    dom = dominant_joint(seq.rig)
    for name, chain in chains.items():
        print(name, "tracks, dropped from frame:", lose_tracks(seq.tracks, seq.mesh.faces, dom, chain, seq.tracks.ref))
    care = ~(torch.from_numpy(occluder(args.animal, len(r6d), 384)).to(dev) & (seq.mask < 0.5))
    r6d, _ = search(seq, seq.mesh.verts, r6d, t, chains, care, args.motion)
    for chain in chains.values():
        t[:, chain] = 0.0
    V = linear_blend_skinning(seq.rig, seq.mesh.verts, *forward_kinematics(seq.rig, r6d, t))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(args.out) / "stage1.npz", r6d=r6d.cpu().numpy(), t=t.cpu().numpy(), verts=V.cpu().numpy(), frozen=s1["frozen"])


if __name__ == "__main__":
    main()

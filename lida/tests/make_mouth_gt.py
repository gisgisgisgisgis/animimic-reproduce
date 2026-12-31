"""A mouth-opening sequence with known answers, for growing joints from the residual (../grow_from_residual).

No video model, SAM2, AllTracker or VGGT: the rig of --src (which has a jaw) is posed with a scripted motion, rendered
from the sequence camera, and the masks, depth and tracks come from the same render. The motion has three kinds of parts:
  persistent, needed:  the jaw opens twice (about half the frames), the neck and head nod, the tail wags;
  sporadic (a stand-in for a video-model glitch): one ear flicks in two frames only;
  still:               everything else (legs, eyelids, ...), so a joint grown there is a wrong pick.
--jaw_deg 0 writes the control: the same motion with the mouth shut. A negative --jaw_deg closes the jaw from an open rest
pose (a mesh made from an open-mouth frame, 12-19): it closes twice and reopens; gt.json then stores the size of the
turn from rest per frame and jaw_turn "close".

Frame 0 is the rest pose (12-17): Stage 1 lifts the frame-0 track pixels onto the REST mesh (sequence.build_tracks), as
in the real pipeline where the mesh is built from frame 0. The first version had the head nodded 7.2 deg and the tail
wagged at frame 0, so the lifted points around the mouth sat on the wrong lip (4.9 px off at frame 0, 13.7 px with the
mouth open, even at the true pose) and L_track held every fitted jaw shut. Each nod/wag curve is now
a * (sin(w t + phase) - sin(phase)); --no-frame0_rest writes the old motion.

  .venv/bin/python tests/make_mouth_gt.py --src data/<sequence with a hand-made rig> --dst data/<test video>
  .venv/bin/python tests/make_mouth_gt.py --src data/<sequence with a hand-made rig> --dst data/<control> --jaw_deg 0
Writes frames/, masks/, tracks.npz, depth.npz, the rig files (links), gt.npz (posed vertices, joint rotations) and
gt.json (the motion, the jaw angle per frame, which joints move).
"""
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animamimic.baked import rasterize  # noqa: E402
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.render import RasterRenderer, render_in_chunks  # noqa: E402
from animamimic.rig import forward_kinematics, linear_blend_skinning, matrix_to_rotation_6d  # noqa: E402


def axis_angle(axis, deg):
    a = torch.as_tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    t = math.radians(deg)
    K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def jaw_curve(T, deg):
    """Closed at frame 0; opens twice and holds: about half the frames are more than half open."""
    key = [(0, 0), (3, 0), (7, 1), (12, 1), (15, 0), (18, 0), (22, 1), (26, 1), (29, 0), (31, 0)]
    xs = np.array([k[0] for k in key], float) * (T - 1) / 31.0
    return deg * np.interp(np.arange(T), xs, [k[1] for k in key])


def render_targets(mesh, verts, cam, dst, sigma=1e-6, track_stride=4):
    """Write what Stage 1 reads, all from one render of the posed vertices (T, V, 3): frames/, masks/, depth.npz and
    tracks.npz. Returns (face of every track, its barycentrics, visible (T, N))."""
    T = len(verts)
    # frames and masks: the same renderer and texture Stage 1 uses, with sharp edges
    renderer = RasterRenderer(mesh, cam, torch.device("cpu"), sigma=sigma)
    rgb, alpha = render_in_chunks(renderer, verts)
    for f in range(T):
        Image.fromarray((rgb[f].clamp(0, 1).numpy() * 255).round().astype(np.uint8)).save(dst / "frames" / f"{f:05d}.png")
        Image.fromarray(((alpha[f] > 0.5).numpy() * 255).astype(np.uint8)).save(dst / "masks" / f"{f:05d}.png")

    # depth (camera z, hard z-buffer) and tracks (a pixel grid on frame 0 carried by the surface)
    n = cam.image_size
    faces = mesh.faces
    depth, fid0, bary0 = [], None, None
    zbufs = []
    for f in range(T):
        xy, z = cam.project(verts[f])
        face, bary, zb = rasterize(xy[faces] - 0.5, z[faces], n, n)
        zbufs.append(zb)
        if f == 0:
            fid0, bary0 = face, bary
        d = zb.clone()
        d[~torch.isfinite(d)] = float(zb[torch.isfinite(zb)].max())
        depth.append(d)
    depth = torch.stack(depth)
    s = track_stride
    ys, xs = torch.meshgrid(torch.arange(s // 2, n, s), torch.arange(s // 2, n, s), indexing="ij")
    ys, xs = ys.reshape(-1), xs.reshape(-1)
    hit = fid0[ys, xs] >= 0
    ys, xs = ys[hit], xs[hit]
    tf, tb = fid0[ys, xs], bary0[ys, xs]
    pts = (verts[:, faces[tf]] * tb[None, :, :, None]).sum(2)  # (T, N, 3)
    xy, z = cam.project(pts)
    tol = 0.01 * float(z[0].median())
    visible = torch.zeros(T, len(tf), dtype=torch.bool)
    for f in range(T):
        px = (xy[f] - 0.5).round().long()
        inside = (px >= 0).all(-1) & (px < n).all(-1)
        zb = torch.full((len(tf),), float("inf"))
        zb[inside] = zbufs[f][px[inside, 1], px[inside, 0]]
        visible[f] = inside & (z[f] <= zb + tol)
    np.savez(dst / "tracks.npz", xy=xy.numpy().astype(np.float32), visible=visible.numpy())
    np.savez(dst / "depth.npz", depth=depth.numpy().astype(np.float32))
    return tf, tb, visible


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--jaw", default="jaw")
    ap.add_argument("--jaw_deg", type=float, default=35.0)
    ap.add_argument("--nod", default="neck1:8,head:10", help="joint:amplitude_deg about the lateral axis")
    ap.add_argument("--wag", default="tail0:10,tail1:12,tail2:14,tail3:16", help="joint:amplitude_deg about the up axis")
    ap.add_argument("--flick", default="earL:30", help="joint:deg, only in --flick_frames")
    ap.add_argument("--flick_frames", default="10,11")
    ap.add_argument("--track_stride", type=int, default=4, help="pixel spacing of the frame-0 track grid")
    ap.add_argument("--sigma", type=float, default=1e-6)
    ap.add_argument("--frame0_rest", action=argparse.BooleanOptionalAction, default=True,
                    help="subtract each curve's frame-0 value so that frame 0 is the rest pose (see the docstring)")
    args = ap.parse_args()
    z0 = 1.0 if args.frame0_rest else 0.0

    src, dst = Path(args.src), Path(args.dst)
    (dst / "frames").mkdir(parents=True, exist_ok=True)
    (dst / "masks").mkdir(parents=True, exist_ok=True)
    glb = RiggedGLB(src / "rigged.glb")
    names = [glb.g.nodes[n].name for n in glb.joint_nodes]
    mesh, rig = glb.mesh(), glb.rig()
    rig64 = rig.to("cpu", torch.float64)
    cam = Camera.from_json(src / "camera.json", "cpu")
    T, K = args.frames, len(names)
    J = {n: i for i, n in enumerate(names)}
    limits = json.load(open(src / "joint_limits.json"))["joints"] if (src / "joint_limits.json").exists() else {}

    # axes: lateral from the jaw hinge (or the hips), up = world y made orthogonal to it
    if args.jaw in limits and limits[args.jaw].get("type") == "hinge":
        lateral = np.array(limits[args.jaw]["axis"], float)
        jaw_sign = float(limits[args.jaw].get("flex_sign", 1))
    else:
        js = rig.joints.numpy()
        left = [i for n, i in J.items() if n.lower().startswith(("femurl", "femur_l"))]
        right = [i for n, i in J.items() if n.lower().startswith(("femurr", "femur_r"))]
        lateral = js[left[0]] - js[right[0]]
        jaw_sign = 1.0
    lateral /= np.linalg.norm(lateral)
    up = np.array([0.0, 1.0, 0.0]) - lateral[1] * lateral
    up /= np.linalg.norm(up)

    # which way opens the jaw: its vertices must move down (against `up`)
    Wj = torch.zeros(len(mesh.verts), dtype=torch.float64)
    Wj.index_add_(0, torch.arange(len(mesh.verts)).repeat_interleave(rig.skin_idx.shape[1]),
                  (rig.skin_w.double() * (rig.skin_idx == J[args.jaw]).double()).reshape(-1))
    jaw_v = Wj > 0.5
    R = torch.eye(3, dtype=torch.float64).repeat(1, K, 1, 1)
    R[0, J[args.jaw]] = axis_angle(lateral, 20.0 * jaw_sign)
    A_r, A_t = forward_kinematics(rig64, matrix_to_rotation_6d(R), torch.zeros(1, K, 3, dtype=torch.float64))
    moved = linear_blend_skinning(rig64, mesh.verts.double(), A_r, A_t)[0] - mesh.verts.double()
    if float((moved[jaw_v] @ torch.from_numpy(up)).mean()) > 0:
        jaw_sign = -jaw_sign

    # the motion
    t = np.arange(T) / max(T - 1, 1)
    jaw = jaw_curve(T, args.jaw_deg)
    R = torch.eye(3, dtype=torch.float64).repeat(T, K, 1, 1)
    moving = {}
    for f in range(T):
        R[f, J[args.jaw]] = axis_angle(lateral, jaw[f] * jaw_sign)
    if args.jaw_deg != 0:
        moving[args.jaw] = "persistent: " + ("opens" if args.jaw_deg > 0 else "closes") + " twice"
    for k, item in enumerate(filter(None, args.nod.split(","))):
        n, a = item.split(":")
        for f in range(T):
            R[f, J[n]] = axis_angle(lateral, float(a) * (math.sin(2 * math.pi * t[f] + 0.8 * k) - z0 * math.sin(0.8 * k)))
        moving[n] = f"persistent: nod {a} deg"
    for k, item in enumerate(filter(None, args.wag.split(","))):
        n, a = item.split(":")
        for f in range(T):
            R[f, J[n]] = axis_angle(up, float(a) * (math.sin(4 * math.pi * t[f] + 0.5 * k) - z0 * math.sin(0.5 * k)))
        moving[n] = f"persistent: wag {a} deg"
    flick_frames = [int(x) for x in args.flick_frames.split(",") if x]
    for item in filter(None, args.flick.split(",")):
        n, a = item.split(":")
        for f in flick_frames:
            R[f, J[n]] = axis_angle(lateral, float(a))
        moving[n] = f"sporadic: {a} deg in frames {flick_frames}"
    r6d = matrix_to_rotation_6d(R)
    A_r, A_t = forward_kinematics(rig64, r6d, torch.zeros(T, K, 3, dtype=torch.float64))
    verts = linear_blend_skinning(rig64, mesh.verts.double(), A_r, A_t).float()  # (T, V, 3)

    tf, _, _ = render_targets(mesh, verts, cam, dst, args.sigma, args.track_stride)
    faces = mesh.faces
    np.savez_compressed(dst / "gt.npz", verts=verts.numpy(), r6d=r6d.float().numpy(), joint_names=np.array(names))

    for name in ("rigged.glb", "joint_limits.json", "texture_baked.json", "texture_baked.npz", "texture_baked.png",
                 "textured_rest.glb"):
        if (src / name).exists() and not (dst / name).exists():
            os.symlink(os.path.relpath((src / name).resolve(), dst), dst / name)
    shutil.copy(src / "camera.json", dst / "camera.json")
    shutil.copy(dst / "frames" / "00000.png", dst / "reference.png")
    still = [nm for nm in names if nm not in moving]
    info = {"src": str(src), "frames": T, "jaw": args.jaw, "jaw_deg_per_frame": [round(abs(float(a)), 2) for a in jaw],
            "jaw_turn": "open" if args.jaw_deg >= 0 else "close",
            "jaw_sign": jaw_sign, "lateral_axis": lateral.round(4).tolist(), "up_axis": up.round(4).tolist(),
            "moving": moving, "still": still, "flick_frames": flick_frames, "tracks": int(len(tf)),
            "tracks_on_jaw": int(jaw_v[faces[tf]].any(-1).sum()),
            "open_frames": int((np.abs(jaw) > 0.5 * abs(args.jaw_deg)).sum()) if args.jaw_deg != 0 else 0,
            "frame0_rest": bool(args.frame0_rest)}
    json.dump(info, open(dst / "gt.json", "w"), indent=1)
    (dst / "READY").touch()
    print(json.dumps({k: v for k, v in info.items() if k != "jaw_deg_per_frame"}, indent=1))


if __name__ == "__main__":
    main()

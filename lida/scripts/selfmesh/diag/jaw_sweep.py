"""Does the Stage 1 loss prefer an open jaw? Take a Stage 1 result, set only the jaw's hinge angle on chosen frames
to a range of values, and print each frame's loss terms (same weights and renderer settings as the run).
  .venv/bin/python jaw_sweep.py <seq> <stage1.npz> <frames comma list> [angles comma list]   (repo root, CPU)
Per frame: rgb, mask, part (L1 inside the jaw's image box), track (mean px error of that frame's visible tracks,
in units of the image size as in track_loss), and E = rgb + mask + 2 part + 10 track. Smoothness over time and
the rigidity of edges outside the jaw are left out."""
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.limits import axis_angle_to_matrix  # noqa: E402
from animamimic.losses import point_positions  # noqa: E402
from animamimic.render import build_renderer  # noqa: E402
from animamimic.rig import forward_kinematics, linear_blend_skinning, matrix_to_rotation_6d  # noqa: E402
from animamimic.sequence import load_sequence  # noqa: E402

torch.set_num_threads(3)
seq_dir, res = sys.argv[1], sys.argv[2]
frames = [int(x) for x in sys.argv[3].split(",")]
angles = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "-3,0,5,10,15,20,25,30").split(",")]
dev = torch.device("cpu")
seq = load_sequence(seq_dir, dev, 384, 0)
glb = RiggedGLB(str(Path(seq_dir) / "rigged.glb"))
jn = [glb.g.nodes[n].name for n in glb.joint_nodes]
j = jn.index("jaw")
L = json.load(open(Path(seq_dir) / "joint_limits.json"))["joints"]["jaw"]
ax = torch.tensor(L["axis"], dtype=torch.float32)
ax = ax / ax.norm()
import numpy as np  # noqa: E402
d = np.load(res)
r6d0, t0 = torch.tensor(d["r6d"]), torch.tensor(d["t"])
rig, mesh, cam, tr = seq.rig, seq.mesh, seq.camera, seq.tracks
ren = build_renderer(mesh, cam, dev, "raster", 1e-5)
on = rig.skin_idx == j
part_v = torch.nonzero((rig.skin_w * on).sum(1) >= 0.3).squeeze(1)
jaw_pts = torch.nonzero(((rig.skin_w * on).sum(1)[mesh.faces[tr.face]].mean(1)) >= 0.5).squeeze(1)
S = cam.image_size
ys, xs = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
print(f"{len(part_v)} jaw vertices, {len(jaw_pts)} of {tr.face.shape[0]} tracks on the jaw, image {S}")
for f in frames:
    print(f"frame {f}: jaw tracks visible {int(tr.visible[f, jaw_pts].sum())}")
    print("   angle    rgb     mask    part    track   jawtrk_px   E")
    for a in [None] + angles:
        r6d = r6d0.clone()
        if a is not None:
          R = axis_angle_to_matrix((ax * math.radians(a * L.get("flex_sign", 1)))[None].double()).float()[0]
          r6d[f, j] = matrix_to_rotation_6d(R[None])[0]
        with torch.no_grad():
            A_r, A_t = forward_kinematics(rig, r6d, t0)
            v = linear_blend_skinning(rig, mesh.verts, A_r, A_t)[f:f + 1]
            rgb, mask = ren(v)
            xy, _ = cam.project(point_positions(v, mesh.faces, tr.face, tr.bary))
            pxy, _ = cam.project(v[:, part_v])
            lo, hi = pxy[0].min(0).values - 6, pxy[0].max(0).values + 6
            box = ((xs >= lo[0]) & (xs <= hi[0]) & (ys >= lo[1]) & (ys <= hi[1])).float()
            err = (rgb[0] - seq.rgb[f]).abs().mean(-1)
            part = float((err * box).sum() / box.sum().clamp_min(1))
            e = (xy[0] - tr.xy[f]).norm(dim=-1)
            vis = tr.visible[f]
            track = float(e[vis].mean() / S)
            jv = vis.clone()
            jv[:] = False
            jv[jaw_pts] = vis[jaw_pts]
            jt = float(e[jv].mean()) if jv.any() else float("nan")
            rgb_t = float((rgb[0] - seq.rgb[f]).abs().mean())
            mask_t = float((mask[0] - seq.mask[f]).abs().mean())
            E = rgb_t + mask_t + 2 * part + 10 * track
            print(f"   {'fit' if a is None else f'{a:5.1f}':>5s}  {rgb_t:.5f} {mask_t:.5f} {part:.5f} {track:.5f}  {jt:7.2f}   {E:.5f}")

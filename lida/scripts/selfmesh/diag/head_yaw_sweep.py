"""Does the Stage 1 loss prefer a head turned further toward the camera? Rotate the head joint's subtree about the
camera's vertical axis by an extra angle on chosen frames and print that frame's loss terms (run's settings:
384 px, raster, sigma 1e-5, per-frame depth, w_track 10, w_rigid 10 with the rigid_free joints left out).
  .venv/bin/python head_yaw_sweep.py <seq> <stage1.npz> <frames> <angles> [skin_smooth] [joint]"""
import math, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.cwd()))
from animamimic.gltf_rig import RiggedGLB
from animamimic.limits import axis_angle_to_matrix
from animamimic.losses import normalize_depth_targets, point_positions
from animamimic.render import build_renderer
from animamimic.rig import forward_kinematics, linear_blend_skinning, matrix_to_rotation_6d, rotation_6d_to_matrix
from animamimic.sequence import load_sequence
torch.set_num_threads(3)
seq_dir, res = sys.argv[1], sys.argv[2]
frames = [int(x) for x in sys.argv[3].split(",")]
angles = [float(x) for x in sys.argv[4].split(",")]
ss = int(sys.argv[5]) if len(sys.argv) > 5 else 0
joint = sys.argv[6] if len(sys.argv) > 6 else "head"
dev = torch.device("cpu")
seq = load_sequence(seq_dir, dev, 384, ss)
glb = RiggedGLB(str(Path(seq_dir) / "rigged.glb"))
jn = [glb.g.nodes[n].name for n in glb.joint_nodes]
j = jn.index(joint)
p = seq.rig.parents[j]
d = np.load(res)
r6d0, t0 = torch.tensor(d["r6d"]), torch.tensor(d["t"])
rig, mesh, cam, tr = seq.rig, seq.mesh, seq.camera, seq.tracks
ren = build_renderer(mesh, cam, dev, "raster", 1e-5)
edges = torch.cat([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]).long()
rest_len = (mesh.verts[edges[:, 0]] - mesh.verts[edges[:, 1]]).norm(dim=-1)
keep = rest_len > 1e-6
free = [jn.index(n) for n in ("jaw", "lidUL", "lidDL", "lidUR", "lidDR") if n in jn]
if free:
    on = torch.isin(rig.skin_idx, torch.tensor(free))
    st = (rig.skin_w * on).sum(1) >= 0.05
    keep &= ~(st[edges[:, 0]] | st[edges[:, 1]])
edges, rest_len = edges[keep], rest_len[keep]
rest_len = rest_len.clamp_min(0.25 * rest_len.median())
rest = point_positions(mesh.verts[None], mesh.faces, tr.face, tr.bary)[0]
_, z0 = cam.project(rest)
zt = normalize_depth_targets(tr.depth, z0, tr.visible, "per_frame")
up = cam.R[:, 1].double()
S = cam.image_size
with torch.no_grad():
    A_r0, _ = forward_kinematics(rig, r6d0, t0)
print(f"joint {joint} (parent {jn[p]}), skin_smooth {ss}")
for f in frames:
    print(f"frame {f}:  yaw     rgb     mask    track   depth   rigid    E")
    for a in angles:
        r6d = r6d0.clone()
        Rw = axis_angle_to_matrix((up * math.radians(a))[None])[0].float()
        Gp = A_r0[f, p]
        Rl = rotation_6d_to_matrix(r6d0[f, j])
        r6d[f, j] = matrix_to_rotation_6d((Gp.T @ Rw @ Gp @ Rl)[None])[0]
        with torch.no_grad():
            A_r, A_t = forward_kinematics(rig, r6d, t0)
            v = linear_blend_skinning(rig, mesh.verts, A_r[f:f + 1], A_t[f:f + 1])
            rgb, mask = ren(v)
            xy, z = cam.project(point_positions(v, mesh.faces, tr.face, tr.bary))
            vis = tr.visible[f]
            track = float((xy[0] - tr.xy[f]).norm(dim=-1)[vis].mean() / S)
            depth = float((z[0] - zt[f]).abs()[vis].mean())
            L = (v[0, edges[:, 0]] - v[0, edges[:, 1]]).norm(dim=-1)
            rigid = float(((L - rest_len) / rest_len).pow(2).mean())
            rgb_t = float((rgb[0] - seq.rgb[f]).abs().mean())
            mask_t = float((mask[0] - seq.mask[f]).abs().mean())
            E = rgb_t + mask_t + 10 * track + depth + 10 * rigid
            print(f"        {a:5.1f}  {rgb_t:.5f} {mask_t:.5f} {track:.5f} {depth:.5f} {rigid:.5f}  {E:.5f}")

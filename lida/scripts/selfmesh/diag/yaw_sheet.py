"""Head crops: the video frame, then renders with the jaw at the given angles (everything else from the Stage 1 result).
  .venv/bin/python jaw_sheet.py <seq> <stage1.npz> <frames> <angles> <out.png>"""
import json, math, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path.cwd()))
from animamimic.gltf_rig import RiggedGLB
from animamimic.limits import axis_angle_to_matrix
from animamimic.render import build_renderer
from animamimic.rig import forward_kinematics, linear_blend_skinning, matrix_to_rotation_6d, rotation_6d_to_matrix
from animamimic.sequence import load_sequence
torch.set_num_threads(3)
seq_dir, res, frames, angles, out = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], \
    [float(x) for x in sys.argv[4].split(",")], sys.argv[5]
dev = torch.device("cpu")
seq = load_sequence(seq_dir, dev, 512, 0)
glb = RiggedGLB(str(Path(seq_dir) / "rigged.glb"))
jn = [glb.g.nodes[n].name for n in glb.joint_nodes]
j = jn.index("jaw"); hd = jn.index("head")
L = json.load(open(Path(seq_dir) / "joint_limits.json"))["joints"]["jaw"]
ax = torch.tensor(L["axis"]); ax = ax / ax.norm()
d = np.load(res); r6d0, t0 = torch.tensor(d["r6d"]), torch.tensor(d["t"])
rig, mesh, cam = seq.rig, seq.mesh, seq.camera
ren = build_renderer(mesh, cam, dev, "raster", 1e-6)
with torch.no_grad():
    A0, _ = forward_kinematics(rig, r6d0, t0)
head_v = torch.nonzero(rig.skin_w[:, :][(rig.skin_idx == hd) | (rig.skin_idx == j)].new_zeros(1)).squeeze(1) if False else None
on = (rig.skin_idx == hd) | (rig.skin_idx == j)
hv = torch.nonzero((rig.skin_w * on).sum(1) >= 0.5).squeeze(1)
C = 220
font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 20)
sheet = Image.new("RGB", (60 + C * (1 + len(angles)), 30 + C * len(frames)), "white")
dr = ImageDraw.Draw(sheet)
for k, lab in enumerate(["影片"] + [f"頭偏轉 {a:+g}°" for a in angles]):
    dr.text((60 + C * k + 6, 4), lab, fill="black", font=font)
for r, f in enumerate(frames):
    dr.text((6, 30 + C * r + C // 2), str(f), fill="black", font=font)
    tiles = [seq.rgb[f]]
    for a in angles:
        r6d = r6d0.clone()
        Rw = axis_angle_to_matrix((cam.R[:, 1].double() * math.radians(a))[None])[0].float()
        Gp = A0[f, rig.parents[hd]]
        r6d[f, hd] = matrix_to_rotation_6d((Gp.T @ Rw @ Gp @ rotation_6d_to_matrix(r6d0[f, hd]))[None])[0]
        with torch.no_grad():
            A_r, A_t = forward_kinematics(rig, r6d, t0)
            v = linear_blend_skinning(rig, mesh.verts, A_r, A_t)[f:f + 1]
            rgb, _ = ren(v)
            if a == 0:
                p, _ = cam.project(v[:, hv]); p = p[0]
        tiles.append(rgb[0])
    lo, hi = p.min(0).values, p.max(0).values
    c, h = (lo + hi) / 2, float((hi - lo).max()) * 0.62
    x0, y0 = int(c[0] - h), int(c[1] - h); x1, y1 = int(c[0] + h), int(c[1] + h)
    for k, t in enumerate(tiles):
        im = Image.fromarray((t.clamp(0, 1).numpy() * 255).astype(np.uint8)).crop((x0, y0, x1, y1)).resize((C - 4, C - 4))
        sheet.paste(im, (60 + C * k, 30 + C * r))
sheet.save(out); print(out)

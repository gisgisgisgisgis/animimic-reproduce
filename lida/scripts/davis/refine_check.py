"""Rest mesh before / after shape refinement (mesh_score.py) and an overlay of Stage 1 on the uncropped video.
  python scripts/davis/refine_check.py <animal> <seed> <out prefix>      red = only in the video mask, blue = only in the mesh"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.render import RasterRenderer, render_in_chunks  # noqa: E402
from animamimic.sequence import load_sequence  # noqa: E402
from mesh_score import Clip, load_masks, score  # noqa: E402

a, s, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = torch.device("cuda")
clip, masks, rep, strips, over = Clip(d), load_masks(f"data/davis_bon_{a}"), {}, [], []
own = json.load(open(f"data/davis_bon_{a}/pick.json"))["frame"]
for v, seq in (("before", f"data/davis_bon_{a}"), ("after", f"data/davis_ref_{a}_s{s}")):
    m = RiggedGLB(f"{seq}/rigged.glb").mesh()
    rep[v], im = score(trimesh.Trimesh(m.verts.numpy(), m.faces.numpy(), process=True), a, own, masks, clip, d)
    strips.append(np.concatenate(im, 1)[::2, ::2])
    print(v, {k: x for k, x in rep[v].items() if k != "pieces"}, flush=True)
c = json.load(open(f"data/davis_bon_{a}/davis_crop.json"))
for v, seq in (("bon", f"data/davis_bon_{a}"), ("pose", f"data/davis_bon_{a}"), ("ref", f"data/davis_ref_{a}_s{s}")):
    q = load_sequence(seq, d, 384, 0)
    V = torch.from_numpy(np.load(f"outputs/davis/runs_{v}/{a}/seed{s}/stage1_arap.npz")["verts"]).to(d)
    m, g, row = render_in_chunks(RasterRenderer(q.mesh, q.camera, d, sigma=1e-6), V)[1].cpu().numpy() > 0.5, q.mask.cpu().numpy() > 0.5, []
    for t in (4, 10, 16, 22, 30):
        raw = Image.open(f"/home/kai1115/code/davis/DAVIS/JPEGImages/480p/{c['name']}/{c['davis_frames'][t]:05d}.jpg").convert("RGB")
        im = Image.new("RGB", (c["side"],) * 2, "white")
        im.paste(raw, (-c["crop_left"], -c["crop_top"]))
        im = np.asarray(im.resize((384, 384))).copy()
        im[m[t] & ~g[t]], im[g[t] & ~m[t]] = (60, 60, 255), (255, 40, 40)
        im = Image.fromarray(im[60:320])
        ImageDraw.Draw(im).text((5, 5), f"{v} frame {t}", fill="yellow")
        row.append(np.asarray(im))
    over.append(np.concatenate(row, 1))
json.dump(rep, open(f"{out}.json", "w"), indent=1)
Image.fromarray(np.concatenate(strips)).save(f"{out}_mesh.png")
Image.fromarray(np.concatenate(over)).save(f"{out}_overlay.png")

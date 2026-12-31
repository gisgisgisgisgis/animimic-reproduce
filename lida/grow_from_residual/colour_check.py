"""Independent check: render the fits and compare the colours with the video. The fast fit never looks at colours.

    .venv/bin/python grow_from_residual/colour_check.py --seq ... --rig ... --tracks ... --hand_rig ... --out <the --out of loop.py>

--seq also needs rigged.glb (the painted mesh), frames/ and masks/. Compares step0.pt with the last step: mean |render - video|
(0-255) in a fixed box around the mouth, and in the whole picture. Writes colour.json and colour.mp4 (video | first | last).
"""
import json

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

from loop import arguments
from mouth import Mouth
from resfit import Data, RiggedGLB, pose_all
from animamimic.render import RasterRenderer, render_in_chunks

SIZE = 512


def main():
    a = arguments(__doc__).parse_args()
    if a.hand_rig is None:
        raise SystemExit("colour_check.py needs --hand_rig (it says where the mouth is)")
    D = Data(a.seq, a.rig, a.tracks)
    mouth = Mouth(D, a.hand_rig)
    painted = RiggedGLB(a.seq / "rigged.glb").mesh()
    near = cKDTree(D.V).query(painted.verts.numpy())[1]

    video, inside = [], []
    for p in sorted((a.seq / "frames").glob("*.png")):
        video.append(np.asarray(Image.open(p).convert("RGB").resize((SIZE, SIZE)), np.float32))
        inside.append(np.asarray(Image.open(a.seq / "masks" / p.name).convert("L").resize((SIZE, SIZE))) > 127)
    video = np.stack(video)
    video[~np.stack(inside)] = 255

    steps = sorted(a.out.glob("step*.pt"), key=lambda p: int(p.stem[4:]))
    renderer, box, out, pictures = RasterRenderer(painted, D.cam, torch.device("cpu"), sigma=1e-6), None, {}, [video]
    for name, path in (("first", steps[0]), ("last", steps[-1])):
        c = torch.load(path, weights_only=False)
        V = torch.from_numpy(pose_all(D, c["M"], c["f"])[:, near]).float()
        rgb = render_in_chunks(renderer, V)[0].clamp(0, 1).numpy() * 255
        if box is None:
            xy = D.cam.project(V)[0][:, (mouth.lower | mouth.upper)[near]]
            lo, hi = xy.amin((0, 1)).numpy() - 12, xy.amax((0, 1)).numpy() + 12
            box = [int(q) for q in (*np.maximum(lo, 0), *np.minimum(hi, SIZE - 1))]
        e = np.abs(rgb - video).mean(-1)
        out[name] = dict(joints=len(c["M"].parents), mouth=float(e[:, box[1]:box[3], box[0]:box[2]].mean()), whole=float(e.mean()))
        pictures.append(rgb)
        print(name, out[name], flush=True)
    (a.out / "colour.json").write_text(json.dumps(out, indent=1))
    imageio.mimwrite(a.out / "colour.mp4", list(np.concatenate(pictures, 2).astype(np.uint8)), fps=8, quality=8)


if __name__ == "__main__":
    main()

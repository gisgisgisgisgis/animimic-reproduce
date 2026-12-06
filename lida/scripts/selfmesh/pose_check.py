"""Pose a self-built sequence's rigged.glb with the pipeline's own skinning (animamimic.rig) and render it with its
baked texture from the video camera and two side views: rest, jaw open, eyes closed, both.
  python scripts/selfmesh/pose_check.py --seq data/paper_dog_selfmesh --npz outputs/selfmesh/puppy_fitted.npz \
      --out outputs/selfmesh/puppy_pose_check.png
Jaw: turned about the head's left-right axis until its tip moves down; upper lids +close about the fissure axis, lower
lids -0.35 close.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from animamimic.baked import load_baked_mesh  # noqa: E402
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.render import RasterRenderer  # noqa: E402
from animamimic.rig import forward_kinematics, linear_blend_skinning, matrix_to_rotation_6d  # noqa: E402
from compare_with_paper import side_camera  # noqa: E402


def rot(axis, deg):
    a = torch.tensor(axis, dtype=torch.float32)
    a = a / a.norm()
    th = math.radians(deg)
    K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=torch.float32)
    return torch.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--fit", required=True, help="fit json (for the head and eye axes)")
    ap.add_argument("--species", default="puppy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jaw", type=float, default=28)
    ap.add_argument("--close", type=float, default=30)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--crop", default="", help="x0,y0,x1,y1 as fractions of the image: render at --size, keep this box")
    ap.add_argument("--views", default="video,m45,p60", help="subset of video,m45,p60")
    a = ap.parse_args()
    from build_fitted import fitted_model
    fit = json.load(open(a.fit))
    m, _ = fitted_model(a.species, fit)
    Rw = np.array(fit["transform"]["R"])
    seq = Path(a.seq)
    glb = RiggedGLB(str(seq / "rigged.glb"))
    rig = glb.rig()
    names = [glb.g.nodes[n].name for n in glb.joint_nodes]
    mesh, src = load_baked_mesh(seq)
    rest = glb.mesh().verts
    K = len(names)
    lat = Rw @ m.H[:, 1]
    eye_t = {s: Rw @ m.eye_frames[s][2] for s in "LR"}

    def posed(jaw=0.0, close=0.0):
        R = torch.eye(3).repeat(K, 1, 1)
        if jaw:
            j = names.index("jaw")
            for sg in (1, -1):  # pick the sign that moves the jaw tip down (world +y is up)
                R[j] = rot(lat, sg * jaw)
                Ar, At = forward_kinematics(rig, matrix_to_rotation_6d(R)[None], torch.zeros(1, K, 3))
                tip = rig.joints[j] + 0.5 * (rest.mean(0) * 0)
                v = linear_blend_skinning(rig, rest, Ar, At)[0]
                moved = (v - rest)[rig.skin_idx[:, 0] == j]
                if len(moved) and moved[:, 1].mean() < 0:
                    break
        for s in "LR" if close else ():
            R[names.index("lidU" + s)] = rot(eye_t[s], close)
            R[names.index("lidD" + s)] = rot(eye_t[s], -0.35 * close)
        Ar, At = forward_kinematics(rig, matrix_to_rotation_6d(R)[None], torch.zeros(1, K, 3))
        return linear_blend_skinning(rig, rest, Ar, At)[0]

    cam = Camera.from_json(seq / "camera.json")
    cam.image_size = a.size
    font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 20)
    poses = [("靜止", 0, 0), (f"張嘴 {a.jaw:.0f}°", a.jaw, 0), (f"閉眼 {a.close:.0f}°", 0, a.close),
             ("張嘴＋閉眼", a.jaw, a.close)]
    views = [v for v in [("video", "影片視角", cam), ("m45", "−45°", side_camera(cam, -45.0)),
                         ("p60", "+60°", side_camera(cam, 60.0))] if v[0] in a.views.split(",")]
    box = [int(float(x) * a.size) for x in a.crop.split(",")] if a.crop else None
    rows = []
    for _, vlabel, c in views:
        tiles = []
        for plabel, jw, cl in poses:
            v = posed(jw, cl)[src]
            rgb, _ = RasterRenderer(mesh, c, torch.device("cpu"), sigma=1e-6)(v[None])
            im = Image.fromarray((rgb[0].clamp(0, 1).numpy() * 255).astype(np.uint8))
            if box:
                im = im.crop(box)
            ImageDraw.Draw(im).text((8, 6), f"{plabel}  {vlabel}", fill=(200, 0, 0), font=font)
            tiles.append(np.asarray(im))
        rows.append(np.concatenate(tiles, 1))
    Image.fromarray(np.concatenate(rows, 0)).save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

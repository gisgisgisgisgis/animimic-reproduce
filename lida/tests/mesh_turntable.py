"""Look at a sequence's rest mesh from all around: textured (baked texture) and clay (gray, shaded), so the shape
an image-to-3D model produced can be judged by eye, including the sides frame 0 never saw.

Writes <out>.png (frame 0, then 8 views every 45 degrees around the vertical axis, textured row over clay row)
and <out>.mp4 (a 360 degree turntable, textured | clay). 0 degrees is the input camera. Run in the project's .venv:

  python tests/mesh_turntable.py --seq data/real_camel --out outputs/real_camel/mesh_hunyuan3d --label "Hunyuan3D-2"
"""
import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame_qa_render import side_camera  # noqa: E402

from animamimic.baked import load_baked_mesh  # noqa: E402
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import MeshData  # noqa: E402
from animamimic.render import RasterRenderer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--frames", type=int, default=48, help="turntable frames")
    args = ap.parse_args()
    S, seq = args.size, Path(args.seq)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 22)
    except OSError:
        font = ImageFont.load_default()

    mesh, _ = load_baked_mesh(seq)
    clay = MeshData(mesh.verts, mesh.faces, mesh.uv, torch.full((4, 4, 3), 0.78))
    cam = Camera.from_json(seq / "camera.json")
    cam.image_size = S
    rest = mesh.verts[None]

    @torch.no_grad()
    def view(m, deg):
        rgb, _ = RasterRenderer(m, side_camera(cam, deg), torch.device("cpu"), sigma=1e-6)(rest)
        return (rgb[0].clamp(0, 1).numpy() * 255).round().astype(np.uint8)

    def label(img, text):
        im = Image.fromarray(img)
        ImageDraw.Draw(im).text((8, 6), text, fill=(200, 0, 0), font=font)
        return np.asarray(im)

    frame0 = np.asarray(Image.open(seq / "frame0.png").convert("RGB").resize((S, S), Image.LANCZOS))
    angles = list(range(0, 360, 45))
    top = [label(frame0, "第 0 幀（輸入）")] + [label(view(mesh, a), f"{a}°") for a in angles]
    blank = np.full_like(frame0, 255)
    bottom = [label(blank, f"{args.label} 素模")] + [view(clay, a) for a in angles]
    grid = np.concatenate([np.concatenate(top, 1), np.concatenate(bottom, 1)], 0)
    imageio.imwrite(f"{args.out}.png", grid)

    frames = []
    for k in range(args.frames):
        a = 360.0 * k / args.frames
        frames.append(np.concatenate([label(view(mesh, a), f"{args.label}  {a:.0f}°"), view(clay, a)], 1))
    imageio.mimsave(f"{args.out}.mp4", frames, fps=12, macro_block_size=2, quality=9)
    print(f"wrote {args.out}.png/.mp4 ({mesh.verts.shape[0]} vertices, {mesh.faces.shape[0]} faces)")


if __name__ == "__main__":
    main()

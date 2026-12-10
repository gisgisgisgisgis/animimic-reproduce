"""4 x 4 video of one DAVIS run: the inputs in the first column, each method at 4 views in the others.

  column 1: original video | rigging (UniRig skeleton, posed by Stage 1, over the grey mesh) |
            mesh (the TRELLIS.2 mesh at rest, grey and turning 360 deg over the clip) | uncropped DAVIS frames with the crop box
  column 2-4: Stage 1 | S1+ARAP | S1+FEM, each at the input view, +90, +180 and +270 deg (rows)

  python scripts/davis/grid_video.py --seq data/davis_t2_bear --run outputs/davis/runs_t2/bear/seed0 \
      --out outputs/davis/grid_t2/bear_seed0 --title "熊 seed 0"
"""
import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from animamimic.baked import load_baked_mesh  # noqa: E402
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import MeshData, RiggedGLB  # noqa: E402
from animamimic.render import RasterRenderer, render_in_chunks  # noqa: E402
from animamimic.rig import forward_kinematics  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
VIEWS = [(0.0, "輸入視角"), (90.0, "+90°"), (180.0, "+180°"), (270.0, "+270°")]


def turned(cam, degrees):
    """The camera orbited by `degrees` about the vertical axis through the origin (the object's center)."""
    a = np.radians(degrees)
    Y = torch.tensor([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]], dtype=cam.R.dtype,
                     device=cam.R.device)
    return Camera(Y.T @ cam.R, cam.T, cam.fov_deg, cam.image_size)


def fit(cam, pts, margin=0.9):
    """Widen the field of view (never narrow it) so every point in pts (..., 3) lands within `margin` of the
    image half-width; the turned views of a large animal like the elephant otherwise leave the frame."""
    import math
    v = cam.to_view(pts.reshape(-1, 3).to(cam.R.device))
    s = 1.0 / math.tan(math.radians(cam.fov_deg) / 2.0)
    m = float((s * v[:, :2].abs() / v[:, 2:].clamp_min(1e-6)).max())
    if m <= margin:
        return cam
    return Camera(cam.R, cam.T, 2.0 * math.degrees(math.atan(m / (margin * s))), cam.image_size)


def grey(rig_mesh, cam, verts, device, sigma):
    """Flat-shaded grey render of one frame (V, 3) with a headlight: the shade per vertex is written into the u
    coordinate of a grey ramp texture, since RasterRenderer only draws textures."""
    ramp = torch.linspace(0.18, 0.92, 256)[None, :, None].expand(2, 256, 3).contiguous()
    faces = rig_mesh.faces
    mesh = MeshData(verts.cpu(), faces, torch.zeros(len(verts), 2), ramp)
    r = RasterRenderer(mesh, cam, device, sigma=sigma)
    v = verts.to(device)
    tri = v[r.faces]
    fn = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = torch.zeros_like(v)
    for k in range(3):
        n = n.index_add(0, r.faces[:, k], fn)
    n = torch.nn.functional.normalize(n, dim=-1, eps=1e-8)
    light = torch.nn.functional.normalize(r.eye[None] - v, dim=-1, eps=1e-8)
    shade = 0.15 + 0.85 * (n * light).sum(-1).abs()
    r.uv = torch.stack([shade.clamp(0, 1), torch.full_like(shade, 0.5)], -1)
    with torch.no_grad():
        rgb, _ = r(v[None])
    return rgb[0].clamp(0, 1).cpu().numpy()


def label(img, text, font):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 30], fill=(255, 255, 255))
    d.text((8, 2), text, fill=(0, 0, 0), font=font)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--run", required=True, help="folder with stage1.npz, stage1_arap.npz, fem/stage2.npz")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--title", default="")
    ap.add_argument("--timing", default=None, help="timing file (lines: step animal seedN seconds)")
    ap.add_argument("--davis", default="/home/kai1115/code/davis/DAVIS", help="DAVIS root, for the uncropped frames")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--sigma", type=float, default=1e-6)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    S, device, seq, run = args.size, torch.device(args.device), Path(args.seq), Path(args.run)
    font, small = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 22)
    to8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)  # noqa: E731
    video = np.stack([np.asarray(Image.open(f).convert("RGB").resize((S, S), Image.LANCZOS))
                      for f in sorted((seq / "frames").glob("*.png"))])
    T = len(video)
    glb = RiggedGLB(seq / "rigged.glb")
    rig_mesh, rig = glb.mesh(), glb.rig()
    tex_mesh, src = load_baked_mesh(seq)
    cam = Camera.from_json(seq / "camera.json", device)
    cam.image_size = S
    methods = {"Stage 1": run / "stage1.npz", "S1+ARAP": run / "stage1_arap.npz", "S1+FEM": run / "fem" / "stage2.npz"}

    # columns 2-4; the turned views are zoomed out (same zoom for all three methods) if the animal would leave them
    allV = {n: torch.from_numpy(np.load(p)["verts"]).float() for n, p in methods.items()}
    sample = torch.cat([v[:, ::50] for v in allV.values()])
    view_cams = [cam if a == 0 else fit(turned(cam, a), sample) for a, _ in VIEWS]
    cols = {}
    for name, V in allV.items():
        V = V[:, src]
        cols[name] = [to8(render_in_chunks(RasterRenderer(tex_mesh, c, device, sigma=args.sigma),
                                           V.to(device))[0].cpu().numpy()) for c in view_cams]
        print(name, "rendered", flush=True)

    # column 1, row 2: Stage 1 skeleton over the posed grey mesh
    s1 = np.load(methods["Stage 1"])
    A_r, A_t = forward_kinematics(rig, torch.from_numpy(s1["r6d"]).float(), torch.from_numpy(s1["t"]).float())
    joints = (A_r @ rig.joints[..., None])[..., 0] + A_t  # (T, K, 3) posed joint positions
    jxy = cam.project(joints.to(device))[0].cpu().numpy()
    V1 = torch.from_numpy(s1["verts"]).float()
    rigging = []
    for k in range(T):
        im = Image.fromarray(to8(0.45 * grey(rig_mesh, cam, V1[k], device, args.sigma) + 0.55))
        d = ImageDraw.Draw(im)
        for j, p in enumerate(rig.parents):
            if p >= 0:
                d.line([tuple(jxy[k, p]), tuple(jxy[k, j])], fill=(220, 40, 40), width=3)
        for j, p in enumerate(rig.parents):
            x, y = jxy[k, j]
            r = 6 if p < 0 else 4
            d.ellipse([x - r, y - r, x + r, y + r], fill=(30, 90, 220) if p < 0 else (250, 170, 0), outline=(0, 0, 0))
        rigging.append(np.asarray(im))
    # column 1, row 3: the mesh at rest, turning once over the clip
    fov = max(fit(turned(cam, a), rig_mesh.verts[::50]).fov_deg for a in range(0, 360, 15))
    spin = Camera(cam.R, cam.T, fov, S)
    mesh_col = [to8(grey(rig_mesh, turned(spin, 360.0 * k / T), rig_mesh.verts, device, args.sigma)) for k in range(T)]
    print("rigging and mesh rendered", flush=True)

    # column 1, row 4: the uncropped DAVIS frames (the square crop the pipeline used drawn in red), and the timing
    crop = json.load(open(seq / "davis_crop.json"))
    lines = [f"{args.title} · TRELLIS.2 + CoWTracker"]
    if args.timing and Path(args.timing).exists():
        seed = run.name
        t = {ln.split()[0]: float(ln.split()[3]) for ln in open(args.timing) if ln.split()[2] == seed}
        lines += [f"Stage 1 之後多花的時間：ARAP {t.get('arap', float('nan')):.0f} s",
                  f"FEM {t.get('stage2', float('nan')):.0f} s（{t.get('stage2', float('nan')) / 3600:.1f} h）"]
    raw = []
    for i in crop["davis_frames"][:T]:
        im = Image.open(Path(args.davis) / "JPEGImages/480p" / crop["name"] / f"{i:05d}.jpg").convert("RGB")
        k = S / im.width
        im = im.resize((S, round(im.height * k)), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        x0, y0, side = crop["crop_left"] * k, crop["crop_top"] * k, crop["side"] * k
        d.rectangle([x0, y0, x0 + side, y0 + side], outline=(230, 30, 30), width=2)
        cell = Image.new("RGB", (S, S), (255, 255, 255))
        cell.paste(im, (0, 36))
        d = ImageDraw.Draw(cell)
        for j, ln in enumerate(lines):
            d.text((10, 36 + im.height + 10 + 30 * j), ln, fill=(0, 0, 0), font=small)
        raw.append(np.asarray(cell))

    first = [[label(f, "輸入影片（裁切、去背後）", font) for f in video],
             [label(f, "Rigging（UniRig 骨架，Stage 1 姿勢）", font) for f in rigging],
             [label(f, "Mesh（TRELLIS.2，靜止姿勢旋轉）", font) for f in mesh_col],
             [label(f, "原始影片（裁切前，紅框為裁切範圍）", font) for f in raw]]
    grid = []
    for k in range(T):
        rows = []
        for r, (_, vname) in enumerate(VIEWS):
            tiles = [first[r][k]] + [label(cols[n][r][k], f"{n}（{vname}）", font) for n in methods]
            rows.append(np.concatenate(tiles, axis=1))
        grid.append(np.concatenate(rows, axis=0))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fps = json.load(open(seq / "davis_crop.json"))["fps"]
    imageio.mimsave(f"{args.out}.mp4", grid * 2, fps=fps, macro_block_size=2, quality=8)
    imageio.imwrite(f"{args.out}.png", grid[T // 2][::2, ::2])
    print(f"wrote {args.out}.mp4 {grid[0].shape} {T} frames at {fps} fps", flush=True)


if __name__ == "__main__":
    main()

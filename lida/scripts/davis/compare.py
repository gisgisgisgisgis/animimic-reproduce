"""Stage 1 vs Stage 1 + ARAP vs Stage 1 + FEM (Stage 2) on one DAVIS sequence, from the same Stage 1 result.

Scores each result against the 32 input frames (SSIM, LPIPS AlexNet and VGG, silhouette IoU against the DAVIS
masks) and on the surface itself (edge-stretch p99 and jitter, as tools/surface_distortion.py), and writes a video:
rows = input view, +45 deg, -45 deg (the paper's views), +90 deg; columns = input video | Stage 1 | S1+ARAP | S1+FEM.
Every view of every method is also written alone to <out>_views/<method>/<view>.mp4 (and the input video to
<out>_views/input.mp4) for the novel-view metrics (tools/nv_metrics_*.py).

  python scripts/davis/compare.py --seq data/davis_bear --run outputs/davis/runs/bear/seed0 --out outputs/davis/compare/bear_seed0
"""
import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import lpips
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from paper_metrics import scores  # noqa: E402

from animamimic.baked import load_baked_mesh  # noqa: E402
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.render import RasterRenderer, render_in_chunks  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
ANGLES = (0.0, 45.0, -45.0, 90.0)  # input view, the paper's two novel views, and the front (legs crossing)
VIEW_KEYS = ("input", "p45", "m45", "p90")
VIEW_DIR = {"Stage 1": "stage1", "S1+ARAP": "s1_arap", "S1+FEM": "s1_fem"}


def side_camera(cam, degrees):
    a = np.radians(degrees)
    Y = torch.tensor([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]], dtype=cam.R.dtype,
                     device=cam.R.device)
    return Camera(Y.T @ cam.R, cam.T, cam.fov_deg, cam.image_size)


def iou(a, b):
    return float(np.mean([(x & y).sum() / max((x | y).sum(), 1) for x, y in zip(a, b)]))


def surface_stats(rest, faces, V):
    """Edge-stretch p99 and jitter, exactly as tools/surface_distortion.py."""
    V0 = rest.double()
    key = torch.round(V0 * 1e5).long()
    _, weld = torch.unique(key, dim=0, return_inverse=True)
    edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    we = torch.sort(weld[edges], dim=1).values
    _, first = np.unique(we.numpy(), axis=0, return_index=True)
    edges = edges[torch.from_numpy(np.sort(first))]
    edges = edges[weld[edges[:, 0]] != weld[edges[:, 1]]]
    l0 = (V0[edges[:, 0]] - V0[edges[:, 1]]).norm(dim=-1)
    l0 = l0.clamp_min(0.25 * l0.median())
    size = float((V0.max(0).values - V0.min(0).values).max())
    V = V.double()
    strain = ((V[:, edges[:, 0]] - V[:, edges[:, 1]]).norm(dim=-1) / l0 - 1.0).abs()
    jitter = (V[2:] - 2 * V[1:-1] + V[:-2]).norm(dim=-1).mean(-1) / size * 100
    return {"stretch_p99_pct": round(float(strain.quantile(0.99, dim=1).mean()) * 100, 2),
            "stretch_mean_pct": round(float(strain.mean()) * 100, 3),
            "jitter_pct": round(float(jitter.mean()), 4)}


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
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--sigma", type=float, default=1e-6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fem", default=None, help="stage2.npz to use instead of <run>/fem/stage2.npz")
    args = ap.parse_args()

    S, device, seq, run = args.size, torch.device(args.device), Path(args.seq), Path(args.run)
    load = lambda f: np.asarray(Image.open(f).convert("RGB").resize((S, S), Image.LANCZOS)).astype(np.float32) / 255.0  # noqa: E731
    video = np.stack([load(f) for f in sorted((seq / "frames").glob("*.png"))])
    masks = np.stack([np.asarray(Image.open(f).convert("L").resize((S, S), Image.NEAREST)) > 127
                      for f in sorted((seq / "masks").glob("*.png"))])
    rig_mesh = RiggedGLB(seq / "rigged.glb").mesh()
    if (seq / "texture_baked.npz").exists():
        mesh, src = load_baked_mesh(seq)
    else:
        mesh, src = rig_mesh, None
    cam = Camera.from_json(seq / "camera.json", device)
    cam.image_size = S
    draw = lambda c, v: [x.cpu() for x in render_in_chunks(RasterRenderer(mesh, c, device, sigma=args.sigma), v.to(device))]  # noqa: E731
    nets = {n: lpips.LPIPS(net=n, verbose=False) for n in ("alex", "vgg")}

    methods = {"Stage 1": run / "stage1.npz", "S1+ARAP": run / "stage1_arap.npz", "S1+FEM": run / "fem" / "stage2.npz"}
    if args.fem:
        methods["S1+FEM"] = Path(args.fem)
    methods = {k: v for k, v in methods.items() if v.exists()}
    print("methods:", {k: str(v) for k, v in methods.items()}, flush=True)
    report, cols = {}, {}
    for name, path in methods.items():
        V = torch.from_numpy(np.load(path)["verts"]).float()
        Vr = V[:, src] if src is not None else V
        rgb, alpha = draw(cam, Vr)
        rgb = rgb.clamp(0, 1).numpy()
        sa, sv = scores(rgb, video, nets["alex"]), scores(rgb, video, nets["vgg"])
        report[name] = {"ssim": sa["ssim"], "lpips_alex": sa["lpips"], "lpips_vgg": sv["lpips"],
                        "mask_iou": round(iou(alpha.numpy() > 0.5, masks), 4),
                        **surface_stats(rig_mesh.verts, rig_mesh.faces, V)}
        cols[name] = [rgb] + [draw(side_camera(cam, a), Vr)[0].clamp(0, 1).numpy() for a in ANGLES[1:]]
        print(name, report[name], flush=True)

    font = ImageFont.truetype(FONT, 20)
    to8 = lambda x: (x * 255).astype(np.uint8)  # noqa: E731
    white = np.full_like(to8(video), 255)
    view_names = ["輸入視角", "+45°", "−45°", "+90°"]
    fps = json.load(open(seq / "davis_crop.json"))["fps"] if (seq / "davis_crop.json").exists() else 12
    views_dir = Path(f"{args.out}_views")
    views_dir.mkdir(parents=True, exist_ok=True)
    save = lambda f, x: imageio.mimsave(f, list(x), fps=fps, macro_block_size=1, quality=9)  # noqa: E731
    save(views_dir / "input.mp4", to8(video))
    for n in methods:
        (views_dir / VIEW_DIR[n]).mkdir(exist_ok=True)
        for v, x in zip(VIEW_KEYS, cols[n]):
            save(views_dir / VIEW_DIR[n] / f"{v}.mp4", to8(x))
    json.dump({"methods": {n: VIEW_DIR[n] for n in methods}, "views": dict(zip(VIEW_KEYS, ANGLES)), "fps": fps},
              open(views_dir / "views.json", "w"), indent=1, ensure_ascii=False)
    rows = []
    for r in range(len(ANGLES)):
        first = to8(video) if r == 0 else white
        first = np.stack([label(f, "輸入影片" if r == 0 else view_names[r], font) for f in first])
        panels = [first] + [np.stack([label(f, f"{n}（{view_names[r]}）", font) for f in to8(cols[n][r])]) for n in methods]
        rows.append(np.concatenate(panels, axis=2))
    grid = np.concatenate(rows, axis=1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(f"{args.out}.mp4", list(grid) * 2, fps=fps, macro_block_size=2, quality=8)
    imageio.imwrite(f"{args.out}.png", np.concatenate([grid[i] for i in (0, len(grid) // 2, len(grid) - 1)], axis=0)[::2, ::2])
    json.dump(report, open(f"{args.out}.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

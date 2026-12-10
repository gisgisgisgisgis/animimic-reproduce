"""Reference-free quality of the rest mesh a DAVIS run starts from (there is no ground-truth 3D for DAVIS animals).

Compares the TRELLIS.2 mesh from frame 0 alone (data/davis_t2_<a>) with the one conditioned on all 32 frames
(data/davis_t2mf_<a>: mean of the per-frame velocities; data/davis_t2mfc_<a>: all frames' tokens concatenated
into one condition), on the mesh the pipeline actually uses (<seq>/rigged.glb, Y up, ground at min y):

  1. input-view fit   silhouette IoU of the mesh against the frame-0 mask after the camera fit (fit_frame0.json)
  2. leg separation   horizontal cross-sections at 4..30 % of the height: share of slices with >= 4 separate pieces of at least
                      15 % of the largest piece's area
                      (4 legs apart; fused or missing legs give fewer) and the median piece count
  3. CLIP             the grey mesh rendered from 8 azimuths: CLIP ViT-L/14 score against "a 3D model of a <animal>"
                      (100 x cosine) and the probability of the right animal among 8 quadrupeds (zero-shot)
  4. integrity        watertight, connected components, genus (handles: 0 for a clean animal), share of
                      self-intersecting faces (pymeshlab)
  5. downstream       S1+ARAP against the video (compare.py: mask IoU, SSIM, LPIPS-vgg, stretch p99), mean of 2 seeds

Writes <out>.json, <out>.md (table) and <out>_meshes.png (grey renders, frame-0 vs all-frames, per animal).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "davis"))

from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from grid_video import grey  # noqa: E402

ANIMALS = {"bear": "bear", "cows": "cow", "elephant": "elephant", "rhino": "rhinoceros"}
NAMES = {"bear": "熊", "cows": "牛", "elephant": "大象", "rhino": "犀牛"}
DISTRACTORS = ["bear", "cow", "elephant", "rhinoceros", "horse", "dog", "pig", "sheep"]
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def leg_separation(tm):
    lo, hi = tm.bounds[0, 1], tm.bounds[1, 1]
    counts = []
    for f in np.arange(0.04, 0.301, 0.02):
        sec = tm.section(plane_origin=[0, lo + f * (hi - lo), 0], plane_normal=[0, 1, 0])
        if sec is None:
            counts.append(0)
            continue
        planar, _ = sec.to_2D()
        areas = np.array([p.area for p in planar.polygons_full])
        # fur tufts and small bumps make tiny extra pieces; a leg is at least 15 % of the largest piece's area
        counts.append(int((areas >= 0.15 * areas.max()).sum()) if len(areas) else 0)
    counts = np.array(counts)
    return {"four_leg_rate": round(float((counts >= 4).mean()), 3), "median_pieces": float(np.median(counts)),
            "pieces": counts.tolist()}


def integrity(tm):
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(tm.vertices, tm.faces))
    ms.compute_selection_by_self_intersections_per_face()
    bad = ms.current_mesh().selected_face_number()
    comps = len(tm.split(only_watertight=False))
    return {"watertight": bool(tm.is_watertight), "components": comps,
            "genus": int(round((2 * comps - tm.euler_number) / 2)),  # tunnels / handles; an animal should have ~0
            "self_intersect_pct": round(100.0 * bad / len(tm.faces), 3)}


def views(mesh, device, size=336):
    v = mesh.verts
    center = (v.max(0).values + v.min(0).values) / 2
    r = float((v - center).norm(dim=-1).max())
    fov = 40.0
    dist = 1.1 * r / math.sin(math.radians(fov / 2))
    out = []
    for az in range(0, 360, 45):
        cam = Camera.look_at(dist, 15.0, az, fov, size, at=tuple(center.tolist()), device=device)
        out.append((grey(mesh, cam, v, device, 1e-6) * 255).astype(np.uint8))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/davis/mesh_quality_t2_vs_t2mf")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    from transformers import CLIPModel, CLIPProcessor
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    with torch.no_grad():
        t = proc(text=[f"a 3D model of a {d}" for d in DISTRACTORS], return_tensors="pt", padding=True).to(device)
        text = torch.nn.functional.normalize(clip.get_text_features(**t), dim=-1)

    variants = {"frame0": ("data/davis_t2_{a}", "outputs/davis/compare_t2_s1arap/{a}_seed{s}.json"),
                "allframes_avg": ("data/davis_t2mf_{a}", "outputs/davis/compare_t2mf_s1arap/{a}_seed{s}.json"),
                "allframes_concat": ("data/davis_t2mfc_{a}", "outputs/davis/compare_t2mfc_s1arap/{a}_seed{s}.json")}
    report, strips = {}, {}
    for a, word in ANIMALS.items():
        for vname, (seq_t, cmp_t) in variants.items():
            seq = Path(seq_t.format(a=a))
            mesh = RiggedGLB(seq / "rigged.glb").mesh()
            tm = trimesh.Trimesh(mesh.verts.numpy(), mesh.faces.numpy(), process=True)  # welds the split vertices
            imgs = views(mesh, device)
            strips[(a, vname)] = imgs
            with torch.no_grad():
                px = proc(images=[Image.fromarray(i) for i in imgs], return_tensors="pt").to(device)
                img = torch.nn.functional.normalize(clip.get_image_features(**px), dim=-1)
            sim = img @ text.T  # (views, classes)
            k = DISTRACTORS.index(word)
            prob = (100.0 * sim).softmax(-1)[:, k]
            r = {"fit_iou_frame0": round(json.load(open(seq / "fit_frame0.json"))["iou"], 4),
                 **leg_separation(tm),
                 "clip_score": round(float(100.0 * sim[:, k].mean()), 2),
                 "clip_prob_correct": round(float(prob.mean()), 3),
                 **integrity(tm)}
            runs = [json.load(open(cmp_t.format(a=a, s=s)))["S1+ARAP"] for s in (0, 1)
                    if Path(cmp_t.format(a=a, s=s)).exists()]
            if runs:
                for key in ("mask_iou", "ssim", "lpips_vgg", "stretch_p99_pct"):
                    r[f"s1arap_{key}"] = round(float(np.mean([x[key] for x in runs])), 4)
            report.setdefault(a, {})[vname] = r
            print(a, vname, r, flush=True)
    json.dump(report, open(f"{args.out}.json", "w"), indent=1, ensure_ascii=False)

    rows = [("fit_iou_frame0", "第 0 格輪廓 IoU ↑"), ("four_leg_rate", "四腳分開比例 ↑"), ("median_pieces", "截面塊數中位數"),
            ("clip_score", "CLIP score ↑"), ("clip_prob_correct", "CLIP 認對動物機率 ↑"), ("components", "連通塊數 ↓"), ("genus", "genus（破洞／把手數）↓"),
            ("self_intersect_pct", "自交面比例 % ↓"), ("s1arap_mask_iou", "S1+ARAP 輪廓 IoU ↑"),
            ("s1arap_ssim", "S1+ARAP SSIM ↑"), ("s1arap_lpips_vgg", "S1+ARAP LPIPS ↓"),
            ("s1arap_stretch_p99_pct", "S1+ARAP 拉伸 p99 % ↓")]
    vtitle = {"frame0": "單格", "allframes_avg": "全部格·平均", "allframes_concat": "全部格·串接"}
    md = []
    for a in ANIMALS:
        md += [f"\n**{NAMES[a]}**\n", "| 指標 | " + " | ".join(vtitle[v] for v in variants) + " |",
               "|---|" + "---|" * len(variants)]
        for key, title in rows:
            md.append(f"| {title} | " + " | ".join(str(report[a][v].get(key, "")) for v in variants) + " |")
    open(f"{args.out}.md", "w").write("\n".join(md) + "\n")

    font = ImageFont.truetype(FONT, 26)
    blocks = []
    for a in ANIMALS:
        for vname, title in (("frame0", "單格（第 0 格）"), ("allframes_avg", "32 格·平均"), ("allframes_concat", "32 格·串接")):
            strip = Image.fromarray(np.concatenate(strips[(a, vname)], axis=1))
            d = ImageDraw.Draw(strip)
            d.rectangle([0, 0, 360, 36], fill=(255, 255, 255))
            d.text((8, 2), f"{NAMES[a]} {title}", fill=(0, 0, 0), font=font)
            blocks.append(np.asarray(strip))
    Image.fromarray(np.concatenate(blocks, axis=0)).save(f"{args.out}_meshes.png")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()

"""Final table of the rest-mesh experiment: single frame 0 | 32-frame average | 32-frame concat | best of N.

Four mesh scores (scripts/davis/mesh_score.py, on each run's shape.obj) and the held-out check: S1+ARAP against the video
(mean of 2 seeds). Best of N was chosen BY the mesh scores, so only the S1+ARAP rows are an independent comparison.
Writes outputs/davis/best_of_n/report.{json,md} and report_meshes.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "davis"))
from mesh_score import ANIMALS, FONT, NAMES, Clip, load_masks, score  # noqa: E402

VARIANTS = {"t2": "單格（第 0 格）", "t2mf": "32 格平均", "t2mfc": "32 格串接", "bon": "多個挑最好"}
ROWS = [("iou_own", "1 輪廓 IoU（自己那格）↑"), ("iou_all", "1 輪廓 IoU（全部可用格）↑"), ("leg_len", "2 第四條腿分開的長度 ↑"),
        ("n_legs", "2 腿數（應為 4）"), ("clip_mean", "3 CLIP 8 視角平均 ↑"), ("clip_worst", "3 CLIP 最差視角 ↑"),
        ("genus", "4 genus（破洞／把手）↓"), ("self_intersect_pct", "4 自交面 % ↓"), ("total", "1–4 總分 ↑"),
        ("mask_iou", "5 S1+ARAP 輪廓 IoU ↑"), ("ssim", "5 S1+ARAP SSIM ↑"), ("lpips_vgg", "5 S1+ARAP LPIPS ↓"),
        ("stretch_p99_pct", "5 S1+ARAP 拉伸 p99 % ↓")]


def main():
    out, device = ROOT / "outputs/davis/best_of_n", torch.device("cuda")
    clip, font, report, strips = Clip(device), ImageFont.truetype(FONT, 22), {}, []
    for a in ANIMALS:
        masks = load_masks(ROOT / f"data/davis_t2_{a}")
        for v, title in VARIANTS.items():
            seq = ROOT / f"data/davis_{v}_{a}"
            own = 0
            if v == "bon":
                pick = json.load(open(seq / "pick.json"))
                own, title = pick["frame"], f"{title}：第 {pick['frame']} 格 seed {pick['seed']}（{pick['candidates']} 個候選）"
            r, imgs = score(trimesh.load(seq / "shape.obj", force="mesh", process=True), a, own, masks, clip, device)
            runs = [json.load(open(ROOT / f"outputs/davis/compare_{v}_s1arap/{a}_seed{s}.json"))["S1+ARAP"] for s in (0, 1)]
            r.update({k: round(float(np.mean([x[k] for x in runs])), 4) for k in ("mask_iou", "ssim", "lpips_vgg", "stretch_p99_pct")})
            report.setdefault(a, {})[v] = r
            im = Image.fromarray(np.concatenate(imgs, 1)[::2, ::2])
            ImageDraw.Draw(im).text((6, 2), f"{NAMES[a]} {title}", fill=(200, 0, 0), font=font)
            strips.append(np.asarray(im))
            print(a, v, r, flush=True)
    json.dump(report, open(out / "report.json", "w"), indent=1, ensure_ascii=False)
    md = []
    for a in ANIMALS:
        md += [f"\n**{NAMES[a]}**\n", "| 指標 | " + " | ".join(VARIANTS.values()) + " |", "|---|" + "---|" * len(VARIANTS)]
        md += [f"| {t} | " + " | ".join(str(report[a][v][k]) for v in VARIANTS) + " |" for k, t in ROWS]
    (out / "report.md").write_text("\n".join(md) + "\n")
    Image.fromarray(np.concatenate(strips)).save(out / "report_meshes.png")


if __name__ == "__main__":
    main()

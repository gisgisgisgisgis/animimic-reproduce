"""Draw the camel comparison table as a PNG, with up/down arrows on each metric and the best value per column on a
green background. Numbers are from outputs/*/compare*.json, rescore_same_model*.json and surface_distortion*.json.

  python tests/metrics_table_png.py --out outputs/real_camel_metrics_table.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
COLS = ["rig", "版本", "SSIM ↑", "LPIPS AlexNet ↓", "LPIPS VGG ↓", "IoU ↑", "拉扯 p99 ↓"]
BETTER = [None, None, "high", "low", "low", "high", "low"]
ROWS = [["UniRig 原本 43", "+ ARAP", 0.870, 0.116, 0.108, 0.835, 8.3],
        ["均勻 109", "+ ARAP", 0.883, 0.093, 0.092, 0.886, 9.8],
        ["109 → 合併到 65", "+ ARAP", 0.882, 0.094, 0.093, 0.885, 9.8],
        ["109 → 合併到 43", "+ ARAP", 0.879, 0.099, 0.096, 0.874, 9.8],
        ["ActionMesh", "—", 0.850, 0.108, 0.110, 0.858, 57.9]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    best = {c: (max if BETTER[c] == "high" else min)(r[c] for r in ROWS) for c in range(2, 7)}
    text = [[r[0], r[1]] + [f"{r[c]:.3f}" if c < 6 else f"{r[c]:.1f}%" for c in range(2, 7)] for r in ROWS]
    fig, ax = plt.subplots(figsize=(11, 3.2), dpi=200)
    ax.axis("off")
    t = ax.table(cellText=text, colLabels=COLS, loc="center", cellLoc="center", colLoc="center",
                 colWidths=[0.19, 0.09, 0.12, 0.16, 0.14, 0.11, 0.13])
    t.auto_set_font_size(False)
    t.set_fontsize(11)
    t.scale(1, 1.75)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if i == 0:
            cell.set_facecolor("#f2f2f2")
            cell.get_text().set_color({"high": "#1a7f37", "low": "#0b5cad"}.get(BETTER[j], "black"))
        elif j >= 2 and ROWS[i - 1][j] == best[j]:
            cell.set_facecolor("#d6f0db")
    fig.text(0.5, 0.04, "↑ 越高越好　↓ 越低越好　綠底 = 該欄最好。SSIM / LPIPS / IoU 在輸入視角量；"
             "拉扯 p99 = 最糟 1% 的邊長變化。DAVIS 駱駝 16 幀，同一個 mesh、貼圖、相機。",
             ha="center", fontsize=8.5, color="#555555")
    plt.savefig(args.out, bbox_inches="tight", facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

"""Draw the camel comparison table as a PNG, with up/down arrows on each metric and the best value per column on a
green background. Numbers are from outputs/*/compare*.json, rescore_same_model*.json, surface_distortion*.json and
leg_crossing.json (front pair, frames in which the far front foot is on the camera side of the near one).

  python tests/metrics_table_png.py --out outputs/real_camel_metrics_table.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
COLS = ["rig", "版本", "SSIM ↑", "LPIPS AlexNet ↓", "LPIPS VGG ↓", "IoU ↑", "拉扯 p99 ↓", "前腿交叉 ↓"]
BETTER = [None, None, "high", "low", "low", "high", "low", "low"]
ROWS = [["UniRig 原本 43", "+ ARAP", 0.870, 0.116, 0.108, 0.835, 8.3, 16],
        ["UniRig 43，腿只前後擺", "+ ARAP", 0.865, 0.123, 0.112, 0.821, 8.3, 0],
        ["均勻 109", "+ ARAP", 0.883, 0.093, 0.092, 0.886, 9.8, 12],
        ["109 → 合併到 65", "+ ARAP", 0.882, 0.094, 0.093, 0.885, 9.8, 11],
        ["109 → 合併到 43", "+ ARAP", 0.879, 0.099, 0.096, 0.874, 9.8, 9],
        ["109 → 43，腿只前後擺", "+ ARAP", 0.876, 0.103, 0.098, 0.865, 9.9, 3],
        ["ActionMesh", "—", 0.850, 0.108, 0.110, 0.858, 57.9, 0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    best = {c: (max if BETTER[c] == "high" else min)(r[c] for r in ROWS) for c in range(2, 8)}
    fmt = {6: lambda v: f"{v:.1f}%", 7: lambda v: f"{v}/16"}
    text = [[r[0], r[1]] + [fmt.get(c, lambda v: f"{v:.3f}")(r[c]) for c in range(2, 8)] for r in ROWS]
    fig, ax = plt.subplots(figsize=(12.5, 4.0), dpi=200)
    ax.axis("off")
    t = ax.table(cellText=text, colLabels=COLS, loc="center", cellLoc="center", colLoc="center",
                 colWidths=[0.21, 0.08, 0.10, 0.14, 0.12, 0.09, 0.11, 0.11])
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
             "拉扯 p99 = 最糟 1% 的邊長變化；前腿交叉 = 16 幀裡遠側前腳跑到近側前腳靠鏡頭那側的幀數。"
             "DAVIS 駱駝 16 幀，同一個 mesh、貼圖、相機。",
             ha="center", fontsize=8.5, color="#555555")
    plt.savefig(args.out, bbox_inches="tight", facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

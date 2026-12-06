"""Leg gaps and body thickness of the two camel meshes, measured two ways.

Left: along the camera's depth (the way weekly slide p.12 measures it). Right: along the camel's own left-right axis
(estimated from the legs), which is fair to a camel standing more obliquely (TRELLIS.2 17.7 deg vs Hunyuan3D 10.1 deg).
Sources: outputs/real_camel{,_trellis2}/leg_gap_axes.json (camera_depth, body_from_legs); torso slice depth measured
like the p.12 number (mid-body vertices, 2-98% quantile extent along camera depth): 28.4% / 34.9%; straightened body
width from the rig-count study in 成果總覽.md: 27.2% / 27.8%.
  .venv/bin/python tests/leg_gap_compare_png.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs/weekly_20261203"))
import make_figs as m  # noqa: E402

m.apply_theme("light")
panels = [
    ("沿相機深度量（第 12 頁的量法）", ["兩隻前腳掌", "兩條前腿下半段", "兩條後腿（腳掌）", "軀幹本身的厚度"],
     [0.7, 1.2, 12.5, 28.4], [4.5, 4.8, 19.6, 34.9], "相機深度方向的距離，模型大小的 %"),
    ("沿駱駝自己的左右軸量（斜站不影響）", ["兩隻前腳掌", "兩條前腿下半段", "兩條後腿（腳掌）", "身體寬度（轉正後）"],
     [3.0, 3.4, 12.4, 27.2], [11.1, 10.9, 19.2, 27.8], "身體左右方向的距離，模型大小的 %"),
]
fig, axs = plt.subplots(1, 2, figsize=(17.28, 6.4))
for i, (ax, (title, rows, hy, tr, xl)) in enumerate(zip(axs, panels)):
    y = np.arange(len(rows))[::-1]
    h = 0.34
    ax.barh(y + h / 2, hy, height=h, color=m.GRAY, zorder=2, label="Hunyuan3D-2")
    ax.barh(y - h / 2, tr, height=h, color=m.BLUE, zorder=2, label="TRELLIS.2")
    for yi, a, b in zip(y, hy, tr):
        ax.text(a + 0.5, yi + h / 2, f"{a:.1f}%", va="center", fontsize=15, color=m.TEXT2)
        ax.text(b + 0.5, yi - h / 2, f"{b:.1f}%", va="center", fontsize=15, color=m.BLUE)
    ax.set_yticks(y)
    ax.set_yticklabels(rows if i == 0 else rows)
    ax.set_xlim(0, 40)
    ax.set_xlabel(xl)
    if i == 0:
        ax.set_ylabel("mesh 的部位", labelpad=12)
    ax.set_title(title, loc="left", pad=12)
    m.style(ax, "x")
axs[1].legend(frameon=False, loc="upper right", fontsize=16)
fig.text(0.01, 0.01, "藍色 > 灰色 ＝ TRELLIS.2 分得比較開。沿相機深度看，TRELLIS.2 的軀幹好像比較厚，但它斜站 17.7°（混元 10.1°）；"
         "轉正後兩個一樣寬，真正的差別是前腿分得開。", fontsize=14.5, color=m.TEXT2)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
out = ROOT / "outputs/real_camel_leg_gap_compare.png"
fig.savefig(out, dpi=150)
print("wrote", out)

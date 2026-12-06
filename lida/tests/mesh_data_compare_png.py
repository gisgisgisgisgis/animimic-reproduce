"""Hunyuan3D-2 vs TRELLIS.2 camel mesh, by the numbers: the mesh itself (top) and the same flow run on it (bottom).

Sources: data/*/fit_frame0.json (camera IoU); outputs/*/leg_gap_axes.json (rest foot gaps, body axis from the legs);
成果總覽.md (body tilt, straightened width, dihedral angle, UniRig joints; TRELLIS.2 fixed 93->43 vs Hunyuan3D 109->43,
both + ARAP, no hinge); outputs/*/leg_tilt.json (lean).
  .venv/bin/python tests/mesh_data_compare_png.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs/weekly_20261203"))
import make_figs as m  # noqa: E402

m.apply_theme("light")
F1P, F2P, F3 = m.F1P, m.F2P, m.F3
F1D = lambda v: f"{v:.1f}°"  # noqa: E731
rows = ["Hunyuan3D-2", "TRELLIS.2"]
col = [m.GRAY, m.BLUE]
mesh = [
    ("相機擬合", [0.869, 0.851], (0.84, 0.88), "第 0 幀剪影的 IoU\n（越高越好）", F3),
    ("身體斜度", [10.1, 17.7], (0, 20), "軀幹相對相機轉了幾度\n（只影響 UniRig）", F1D),
    ("身體寬度", [27.2, 27.8], (0, 32), "轉正後左右寬，模型大小 %\n（兩個差不多）", F1P),
    ("前腳左右間距", [3.0, 11.1], (0, 14), "靜止時，模型大小 %\n（越大越不易交叉）", F1P),
    ("後腳左右間距", [12.4, 19.2], (0, 22), "靜止時，模型大小 %\n（越大越不易交叉）", F1P),
    ("表面粗糙度", [6.1, 9.1], (0, 11), "相鄰面的平均夾角\n（越小越平滑）", F1D),
    ("UniRig 給的關節", [43, 21], (0, 50), "關節數\n（之後都加密再併到 43）", lambda v: f"{v:g}"),
]
flow = [
    ("前腿交叉", [9, 0], (-1, 18), "交叉的幀數，共 16\n（越少越好）", lambda v: f"{v:g}"),
    ("側歪", [5.2, 5.5], (0, 7), "腳往左右歪的量，%\n（越低越好）", F1P),
    ("SSIM", [0.879, 0.893], (0.87, 0.90), "和原影片的結構相似度\n（越高越好）", F3),
    ("LPIPS AlexNet", [0.099, 0.092], (0.085, 0.105), "看起來差多少\n（越低越好）", F3),
    ("LPIPS VGG", [0.096, 0.087], (0.08, 0.10), "看起來差多少\n（越低越好）", F3),
    ("輪廓 IoU", [0.874, 0.902], (0.86, 0.91), "剪影重疊比例\n（越高越好）", F3),
    ("拉扯 p99", [9.8, 10.4], (0, 12), "最糟 1% 的邊長變化，%\n（越低越好）", F1P),
    ("抖動", [0.46, 0.42], (0, 0.55), "每幀表面亂跳的量，%\n（越低越好）", F2P),
]
import matplotlib.ticker  # noqa: E402

ncols = 4
fig = plt.figure(figsize=(17.28, 14.2))
sub = fig.subfigures(2, 1, height_ratios=[2, 2.2], hspace=0.04)
for sf, (title, data) in zip(sub, [("Mesh 本身（兩個都修整成 60000 面、封閉、只有一塊）", mesh),
                                    ("跑同一套流程之後（加密 → 擬合中合併到 43 → ARAP，沒加腿部限制）", flow)]):
    axs = sf.subplots(2, ncols)
    for i, ax in enumerate(axs.flat):
        if i >= len(data):
            ax.set_visible(False)
            continue
        t, v, lim, xl, fmt = data[i]
        m.dots(ax, rows, v, col, lim, xl, fmt, title=t, show_names=(i % ncols == 0), ylabel="", last_below=True)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
    sf.suptitle(title, x=0.01, ha="left", fontsize=21)
    sf.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.14 if data is mesh else 0.21, hspace=1.05, wspace=0.28)
fig.text(0.01, 0.012, "TRELLIS.2 原始輸出：969,566 面、19,190 塊碎片、不封閉，先修成封閉表面才能用。只有一段駱駝影片；換 mesh 時骨架、相機、貼圖也一起換了。",
         fontsize=15, color="#444444")
out = ROOT / "outputs/real_camel_mesh_data_compare.png"
fig.savefig(out, dpi=150, facecolor="white")
print("wrote", out)

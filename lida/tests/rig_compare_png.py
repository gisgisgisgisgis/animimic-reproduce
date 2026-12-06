"""Hunyuan3D-2 vs TRELLIS.2 camel rigs: the three stages (UniRig -> uniform densify -> merged to 43 during the fit),
side view of each, plus joint counts per stage and what the final 43 joints are made of.

Needs the two stage figures from tests/rig_stages_png.py:
  outputs/real_camel/rig_stages.png            (--first data/real_camel --dense data/real_camel_uniform --run outputs/real_camel_merge43)
  outputs/real_camel_trellis2/rig_stages_fix.png (--first data/real_camel_trellis2 --dense data/real_camel_trellis2_uniform_fix
                                                  --run outputs/real_camel_trellis2_fix_merge43)
  .venv/bin/python tests/rig_compare_png.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/STHeiti Light.ttc"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Arial", "Heiti TC"], "font.size": 16, "axes.edgecolor": "#BBBBBB",
                     "xtick.color": "#444444", "ytick.color": "#111111", "axes.labelcolor": "#444444"})
GRAY, BLUE = "#8C8C8C", "#2a78d6"
KIND = [("UniRig 原本的", "#2a78d6"), ("切長骨頭多的", "#eb6834"), ("身體裡補的", "#1baf7a")]  # same colours as the rig figures

stages = {"Hunyuan3D-2": ROOT / "outputs/real_camel/rig_stages.png",
          "TRELLIS.2": ROOT / "outputs/real_camel_trellis2/rig_stages_fix.png"}
counts = {"Hunyuan3D-2": [43, 109, 43], "TRELLIS.2": [21, 93, 43]}
final = {"Hunyuan3D-2": [20, 18, 5], "TRELLIS.2": [19, 12, 12]}  # orig / split / fill kept after merging to 43

fig = plt.figure(figsize=(17.5, 15.2))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.62], width_ratios=[1, 1], hspace=0.2, wspace=0.28)
for r, (name, p) in enumerate(stages.items()):
    im = np.asarray(Image.open(p).convert("RGB"))[:805]  # side view row + its legend (top view row dropped)
    ax = fig.add_subplot(gs[r, :])
    ax.imshow(im)
    ax.axis("off")
    ax.text(-0.005, 0.5, name, transform=ax.transAxes, ha="right", va="center", fontsize=22, rotation=90,
            color=BLUE if name == "TRELLIS.2" else "#111111")

# joints per stage
ax = fig.add_subplot(gs[2, 0])
x = np.arange(3)
for name, c in (("Hunyuan3D-2", GRAY), ("TRELLIS.2", BLUE)):
    v = counts[name]
    ax.plot(x, v, "-o", color=c, lw=2.5, ms=11, label=name)
    for xi, vi in zip(x, v):
        ax.text(xi, vi + (6 if name == "Hunyuan3D-2" else -6), f"{vi}", ha="center",
                va="bottom" if name == "Hunyuan3D-2" else "top", fontsize=16, color=c)
ax.set_xticks(x, ["UniRig 給的", "均勻加密後", "擬合中合併後"])
ax.set_xlim(-0.35, 2.35)
ax.set_ylim(0, 125)
ax.set_ylabel("關節數")
ax.set_title("每個階段的關節數", loc="left", fontsize=19, pad=10)
ax.legend(frameon=False, loc="upper right", fontsize=15)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#E6E6E6")
ax.set_axisbelow(True)
ax.tick_params(length=0)

# what the final 43 are made of
ax = fig.add_subplot(gs[2, 1])
names = list(final)
y = np.arange(len(names))[::-1]
for yi, name in zip(y, names):
    left = 0
    for (lab, c), v in zip(KIND, final[name]):
        ax.barh(yi, v, left=left, color=c, height=0.55, label=lab if name == names[0] else None)
        ax.text(left + v / 2, yi, f"{v}", ha="center", va="center", color="white", fontsize=16)
        left += v
ax.set_yticks(y, names)
for t, name in zip(ax.get_yticklabels(), names):
    t.set_color(BLUE if name == "TRELLIS.2" else "#111111")
ax.set_xlim(0, 43)
ax.set_xlabel("合併後留下的關節數（共 43）")
ax.set_title("合併後 43 個關節是哪裡來的", loc="left", fontsize=19, pad=10)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.5), fontsize=15)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)

fig.text(0.01, -0.025, "灰點叉叉是被合併掉的關節。兩個都是均勻加密（間距 0.08）→ Stage 1 擬合 1500 步時合併到 43 → 再擬合 1500 步；"
         "TRELLIS.2 用的是修正版（骨架和 mesh 對齊）。", fontsize=14.5, color="#444444")
out = ROOT / "outputs/real_camel_rig_compare.png"
fig.savefig(out, dpi=130, facecolor="white", bbox_inches="tight", pad_inches=0.2)
print("wrote", out)

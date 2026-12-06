"""UniRig on the same TRELLIS.2 camel mesh, as used (body turned 17.7 deg to the camera) vs straightened: side view of
both skeletons and joints per body part. Bones were dumped from UniRig's skeleton.fbx with tests/unirig_dump_bones.py
(UniRig's [-1, 1] space; mesh normalised the same way), seed 12345, skeleton step only.
  .venv/bin/python tests/unirig_tilt_compare_png.py <dir with orig_s0/, trellis_straight_s12345/, trellis_straight.obj>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = Path(sys.argv[1])
for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/STHeiti Light.ttc"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Arial", "Heiti TC"], "font.size": 16})
PART = {"頭頸": "#9b59b6", "軀幹": "#2a78d6", "尾巴": "#8C8C8C", "前腿": "#eb6834", "後腿": "#1baf7a"}
items = [("orig_s0", "實際用的（身體斜 17.7°）", ROOT / "data/real_camel_trellis2/input.glb"),
         ("trellis_straight_s12345", "同一個 mesh 轉正", T / "trellis_straight.obj")]


def load(d, mp):
    b = list(json.load(open(T / d / "bones.json")).values())[0]
    h, p = np.array(b["head"]), b["parent"]
    m = trimesh.load(mp, force="mesh", process=False)
    v = (np.asarray(m.vertices) - m.bounds.mean(0)) / (m.extents.max() / 2)
    X = np.c_[v[:, 0], v[:, 1]]
    hx, hz = h[:, 0], h[:, 2]
    top, bot = X[:, 1].max(), X[:, 1].min()
    H, x0, x1 = top - bot, X[:, 0].min(), X[:, 0].max()
    J = len(p)
    kids = [[c for c in range(J) if p[c] == j] for j in range(J)]
    # a leg = a chain that reaches the ground (lowest 20% of the height): walk up from those joints while still in the
    # lower half or on an unbranched chain, stopping at the hip/shoulder branch point. A hanging tail never reaches it.
    leg = hz < bot + 0.2 * H
    for j in np.where(leg.copy())[0]:
        q = p[j]
        while q >= 0 and not leg[q] and (hz[q] < bot + 0.5 * H or len(kids[q]) == 1):
            leg[q] = True
            q = p[q]
    mid = (x0 + x1) / 2
    front = np.zeros(J, bool)
    for j in np.where(leg)[0]:  # front or hind = where the leg's chain joins the body
        q = j
        while p[q] >= 0 and leg[p[q]]:
            q = p[q]
        a = p[q] if p[q] >= 0 else q
        front[j] = hx[a] >= mid
    head = (~leg) & (hx > x1 - 0.30 * (x1 - x0))
    tail = (~leg) & (hx < x0 + 0.12 * (x1 - x0))
    part = np.where(leg & front, "前腿", np.where(leg, "後腿", np.where(head, "頭頸", np.where(tail, "尾巴", "軀幹"))))
    return X, hx, hz, p, part


data = [load(d, mp) for d, _, mp in items]
fig = plt.figure(figsize=(18, 8.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.62], wspace=0.08)
for k, ((X, hx, hz, p, part), (_, name, _)) in enumerate(zip(data, items)):
    ax = fig.add_subplot(gs[0, k])
    ax.scatter(X[::25, 0], X[::25, 1], s=0.6, c="#d4d4d4", zorder=0)
    for j, q in enumerate(p):
        if q >= 0:
            ax.plot([hx[q], hx[j]], [hz[q], hz[j]], c="#333333", lw=1.2, zorder=1)
    for nm, c in PART.items():
        s = part == nm
        ax.scatter(hx[s], hz[s], s=60, c=c, edgecolor="white", linewidth=1.2, zorder=2, label=nm)
    ax.set_title(f"{name}：{len(p)} 個關節", fontsize=20, pad=10)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#DDDDDD")
    ax.set_xlabel("前後方向（右＝頭）", color="#444444")
    if k == 0:
        ax.set_ylabel("高度", color="#444444")
        ax.legend(frameon=False, loc="upper left", ncol=5, bbox_to_anchor=(0, -0.08), fontsize=16, markerscale=1.2)

ax = fig.add_subplot(gs[0, 2])
names = list(PART)
y = np.arange(len(names))[::-1]
hgt = 0.36
c0 = [int((data[0][4] == n).sum()) for n in names]
c1 = [int((data[1][4] == n).sum()) for n in names]
ax.barh(y + hgt / 2, c0, height=hgt, color="#8C8C8C", label="實際用的（斜 17.7°）")
ax.barh(y - hgt / 2, c1, height=hgt, color="#2a78d6", label="轉正")
for yi, a, b in zip(y, c0, c1):
    ax.text(a + 0.2, yi + hgt / 2, str(a), va="center", fontsize=15, color="#444444")
    ax.text(b + 0.2, yi - hgt / 2, str(b), va="center", fontsize=15, color="#2a78d6")
ax.set_yticks(y, names)
ax.set_xlim(0, max(c0 + c1) + 7)
ax.set_xlabel("關節數")
ax.set_title("每個部位幾個關節", fontsize=20, pad=10, loc="left")
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.42, 0.5), fontsize=14)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#E6E6E6"); ax.set_axisbelow(True); ax.tick_params(length=0)
print({"orig": dict(zip(names, c0)), "straight": dict(zip(names, c1))})
fig.text(0.01, 0.01, "同一個 TRELLIS.2 mesh、同一個 seed（12345），只差 mesh 有沒有轉正；部位按骨鏈自動分：從地面附近的關節往上到肩／髖分岔點＝腿，看接在肩還是髖分前後；其餘最前 30%＝頭頸、最後 12%＝尾巴。",
         fontsize=14, color="#444444")
out = ROOT / "outputs/real_camel_trellis2/unirig_tilt_21_vs_32.png"
fig.savefig(out, dpi=140, facecolor="white", bbox_inches="tight", pad_inches=0.2)
print("wrote", out)

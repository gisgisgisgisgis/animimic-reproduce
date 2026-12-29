"""Hunyuan3D-2 vs TRELLIS.2 camel meshes from frame 0, same views (cut from the existing turntable strips)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/STHeiti Light.ttc"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Arial", "Heiti TC"], "font.size": 18})

strips = {"Hunyuan3D-2": "outputs/real_camel/mesh_hunyuan3d.png", "TRELLIS.2": "outputs/real_camel_trellis2/mesh_trellis2.png"}
views = [(1, "0°（輸入視角）"), (2, "45°"), (3, "90°（後面）"), (5, "180°（另一側）"), (7, "270°（正面）")]


def cut(im, col, row):
    h, w = im.shape[:2]
    cw = w // 9
    return im[row * h // 2 + 40:(row + 1) * h // 2, col * cw:(col + 1) * cw]


ims = {k: np.asarray(Image.open(p).convert("RGB")) for k, p in strips.items()}
rows = [("Hunyuan3D-2\n貼圖", "Hunyuan3D-2", 0), ("Hunyuan3D-2\n素模", "Hunyuan3D-2", 1),
        ("TRELLIS.2\n貼圖", "TRELLIS.2", 0), ("TRELLIS.2\n素模", "TRELLIS.2", 1)]
tiles = {(r, c): cut(ims[key], col, half) for r, (_, key, half) in enumerate(rows) for c, (col, _) in enumerate(views)}
inp = cut(ims["Hunyuan3D-2"], 0, 0)
# one shared vertical crop (ink rows over every tile) keeps all tiles at the same scale
ink = np.zeros(next(iter(tiles.values())).shape[0], bool)
for t in list(tiles.values()) + [inp]:
    ink |= (t < 245).any(2).any(1)
r0, r1 = max(np.where(ink)[0].min() - 6, 0), np.where(ink)[0].max() + 6
tiles = {k: t[r0:r1] for k, t in tiles.items()}
inp = inp[r0:r1]

fig = plt.figure(figsize=(21, 10.6))
gs = fig.add_gridspec(4, 8, width_ratios=[0.62, 1, 0.1] + [1] * 5, hspace=0.12, wspace=0.03)
ax = fig.add_subplot(gs[1:3, 1])
ax.imshow(inp); ax.axis("off"); ax.set_title("第 0 幀（輸入）", fontsize=20, pad=10)
for r, (label, key, half) in enumerate(rows):
    lab = fig.add_subplot(gs[r, 0]); lab.axis("off")
    lab.text(1.0, 0.5, label, ha="right", va="center", fontsize=20,
             color="#2a78d6" if key == "TRELLIS.2" else "#111111", transform=lab.transAxes)
    for c, (col, name) in enumerate(views):
        ax = fig.add_subplot(gs[r, 3 + c])
        ax.imshow(tiles[(r, c)]); ax.axis("off")
        if r == 0:
            ax.set_title(name, fontsize=20, pad=10)
fig.text(0.5, 0.045, "同一張第 0 幀、同樣的相機角度。從後面（90°）和正面（270°）看：混元的駝峰是一道又薄又高的脊、兩條前腿幾乎貼在一起；"
         "TRELLIS.2 的駝峰是圓的，前腿分得開", ha="center", fontsize=16.5, color="#444444")
fig.text(0.5, 0.012, "兩個都是 60000 面；TRELLIS.2 的原始輸出有內層和碎片，這裡是修成封閉表面後的版本", ha="center",
         fontsize=16.5, color="#444444")
fig.savefig("outputs/real_camel_mesh_compare.png", dpi=110, facecolor="white", bbox_inches="tight", pad_inches=0.25)
print("wrote outputs/real_camel_mesh_compare.png")

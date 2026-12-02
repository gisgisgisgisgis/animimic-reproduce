"""Draw the three stages of a densify-then-merge rig over the rest mesh: UniRig's own skeleton, the uniformly
densified one, and what is left after merging during the Stage 1 fit (merged joints shown as faint crosses; bones are
re-attached to the nearest kept ancestor, animamimic.merge.merged_rig). Side view (input camera) and top view.

  .venv/bin/python tests/rig_stages_png.py --first data/real_camel_trellis2 --dense data/real_camel_trellis2_uniform \
      --run outputs/real_camel_trellis2_merge43 --out outputs/real_camel_trellis2/rig_stages.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.merge import merged_rig  # noqa: E402

KIND = {"orig": ("#2a78d6", "UniRig 原本的"), "split": ("#eb6834", "切長骨頭多的"), "fill": ("#1baf7a", "身體裡補的")}


def kind(name):
    return "fill" if name.startswith("fill_") else ("split" if "_s" in name else "orig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/STHeiti Light.ttc"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Arial", "Heiti TC"], "font.size": 15})
    cam = Camera.from_json(Path(args.dense) / "camera.json")
    a, d = RiggedGLB(Path(args.first) / "rigged.glb"), RiggedGLB(Path(args.dense) / "rigged.glb")
    names = lambda g: [g.g.nodes[n].name for n in g.joint_nodes]
    ra, rd = a.rig(), d.rig()
    gone = {int(j) for j, _ in json.load(open(Path(args.run) / "stage1.json"))["merge_order"]}
    rm, keep = merged_rig(rd, [j in gone for j in range(rd.num_joints)])
    nd = names(d)
    v = d.mesh().verts
    stages = [(f"1. UniRig 一開始給的：{ra.num_joints} 個", ra.joints, ra.parents, ["orig"] * ra.num_joints, None),
              (f"2. 均勻加密後：{rd.num_joints} 個", rd.joints, rd.parents, [kind(n) for n in nd], None),
              (f"3. 擬合中合併後：{rm.num_joints} 個", rm.joints, rm.parents, [kind(nd[j]) for j in keep],
               rd.joints[sorted(gone)])]
    side = lambda p: (lambda xy: np.c_[xy[:, 0], -xy[:, 1]])(cam.project(p)[0].numpy())
    top = lambda p: np.c_[p[:, 0].numpy(), -p[:, 2].numpy()]
    near_down = float(cam.R[2, 2]) < 0  # plotted y is -z: "down" is +z, which is nearer the camera if depth falls with z
    toward = "下＝靠近鏡頭" if near_down else "上＝靠近鏡頭"
    fig, axs = plt.subplots(2, 3, figsize=(21, 11.4), height_ratios=[1.75, 1])
    for c, (title, J, P, K, dead) in enumerate(stages):
        for r, (proj, ylab) in enumerate(((side, "側面：高度"), (top, f"上面：左右（{toward}）"))):
            ax, m, q = axs[r, c], proj(v)[::25], proj(J)
            ax.scatter(m[:, 0], m[:, 1], s=0.5, c="#D4D4D4", rasterized=True)
            for j, p in enumerate(P):
                if p >= 0:
                    ax.plot([q[p, 0], q[j, 0]], [q[p, 1], q[j, 1]], c="#444444", lw=1, zorder=2)
            if dead is not None:
                g = proj(dead)
                ax.scatter(g[:, 0], g[:, 1], s=26, marker="x", c="#A8A8A8", lw=1.1, zorder=2,
                           label=f"被合併掉的 {len(g)}")
            for k, (col, lab) in KIND.items():
                s = np.array([x == k for x in K])
                if s.any():
                    ax.scatter(q[s, 0], q[s, 1], s=46, c=col, edgecolor="white", lw=0.8, zorder=3, label=f"{lab} {s.sum()}")
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#DDDDDD")
            ax.set_ylabel(ylab, color="#444444")
            ax.set_xlabel("前後方向（右＝頭）", color="#444444")
            if r == 0:
                ax.set_title(title, fontsize=20, loc="left", pad=10)
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False, fontsize=14, handletextpad=0.2)
    for row in axs:  # same limits in every panel of a row
        xl, yl = np.array([a.get_xlim() for a in row]), np.array([a.get_ylim() for a in row])
        for a in row:
            a.set_xlim(xl[:, 0].min(), xl[:, 1].max())
            a.set_ylim(yl[:, 0].min(), yl[:, 1].max())
    fig.tight_layout()
    fig.savefig(args.out, dpi=110, facecolor="white")
    print("wrote", args.out, [(t, len(k), {x: k.count(x) for x in KIND}) for t, _, _, k, _ in stages])


if __name__ == "__main__":
    main()

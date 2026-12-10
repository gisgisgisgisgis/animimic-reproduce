"""Best-of-N rest mesh: one TRELLIS.2 mesh per frame x seed, scored by scripts/davis/mesh_score.py, best one kept.

  python scripts/davis/best_of_n.py list  <animal> <seed>   batch file for trellis2_frame0_shape.py --batch
  python scripts/davis/best_of_n.py clean <animal> <seed>   same cleanup as the single-frame run, --workers at a time (CPU)
  python scripts/davis/best_of_n.py score <animal>          score every candidate -> scores.json, pick.json, ranking.png

Everything goes to outputs/davis/best_of_n/<animal>/. Candidate f00_s0 is the single-frame method's own mesh recipe.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/davis/best_of_n"


def clean(raw, dst):
    """raw TRELLIS.2 mesh -> <dst>/shape.obj (one closed Y-up surface with 60000 faces), then drop the big files."""
    if (dst / "shape.obj").exists():
        return
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    run = lambda *c: subprocess.run([sys.executable, *map(str, c)], check=True, cwd=ROOT, env=env,  # noqa: E731
                                    stdout=subprocess.DEVNULL)
    run("scripts/real/watertight_from_voxels.py", "--mesh", raw, "--out", tmp / "wt.obj", "--res", 512, "--mode", "visibility")
    run("scripts/real/trellis2_shape_to_seq.py", "--raw", tmp / "wt.obj", "--seq", tmp, "--meshlab_python", sys.executable)
    (tmp / "wt.obj").unlink()
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    print("cleaned", dst.name, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["list", "clean", "score"])
    ap.add_argument("animal")
    ap.add_argument("seed", type=int, nargs="?")
    ap.add_argument("--frames", type=int, nargs="*", default=None, help="default: mesh_score.usable(animal)")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    a, d = args.animal, OUT / args.animal
    if args.frames is None:
        sys.path.insert(0, str(ROOT / "scripts" / "davis"))
        from mesh_score import usable
        args.frames = usable(a)
    (d / "raw").mkdir(parents=True, exist_ok=True)
    names = [f"f{k:02d}_s{args.seed}" for k in args.frames]
    if args.step == "list":
        # same recipe as frame0_rgba.png in the single-frame run: decoded video frame + DAVIS mask as alpha
        import imageio.v3 as iio
        import numpy as np
        from PIL import Image
        src = ROOT / f"data/davis_t2_{a}"
        (d / "input").mkdir(exist_ok=True)
        for k, f in enumerate(iio.imread(src / "input_video.mp4")):
            alpha = np.asarray(Image.open(src / "rgba" / f"{k:05d}.png").getchannel("A"))
            tmp = d / "input" / f"{k:05d}_s{args.seed}.tmp"
            Image.fromarray(np.dstack([f, ((alpha > 127) * 255).astype(np.uint8)]), "RGBA").save(tmp, format="PNG")
            tmp.replace(d / "input" / f"{k:05d}.png")
        json.dump([{"image": str(d / "input" / f"{k:05d}.png"), "seed": args.seed, "out": str(d / "raw" / f"{n}.ply")}
                   for k, n in zip(args.frames, names)], open(d / f"batch_s{args.seed}.json", "w"), indent=0)
        return
    if args.step == "clean":
        def one(n):
            try:
                clean(d / "raw" / f"{n}.ply", d / n)
                return None
            except Exception as ex:  # a broken candidate just drops out of the ranking
                return f"{n}: {ex}"
        with ThreadPoolExecutor(args.workers) as pool:
            bad = [x for x in pool.map(one, names) if x]
        print(f"{len(names) - len(bad)}/{len(names)} cleaned", *bad, sep="\n", flush=True)
        sys.exit(len(bad) > len(names) // 4)

    sys.path.insert(0, str(ROOT / "scripts" / "davis"))
    import numpy as np
    import torch
    import trimesh
    from PIL import Image, ImageDraw, ImageFont
    from mesh_score import Clip, FONT, NAMES, load_masks, score
    device = torch.device("cuda")
    clip, masks = Clip(device), load_masks(ROOT / f"data/davis_t2_{a}")
    report, strips = {}, {}
    for p in sorted(d.glob("f??_s?/shape.obj")):
        n = p.parent.name
        tm = trimesh.load(p, force="mesh", process=True)
        report[n], imgs = score(tm, a, int(n[1:3]), masks, clip, device)
        strips[n] = np.concatenate(imgs, 1)[::2, ::2]
        print(n, report[n]["total"], report[n]["parts"], flush=True)
    rank = sorted(report, key=lambda n: -report[n]["total"])
    json.dump({n: report[n] for n in rank}, open(d / "scores.json", "w"), indent=1)
    json.dump({"name": rank[0], "frame": int(rank[0][1:3]), "seed": int(rank[0][5:]), "candidates": len(rank),
               "total": report[rank[0]]["total"], "frame0_seed0_rank": rank.index("f00_s0") + 1 if "f00_s0" in rank else None},
              open(d / "pick.json", "w"), indent=1)
    font, rows = ImageFont.truetype(FONT, 18), []
    for n in dict.fromkeys(rank[:5] + ["f00_s0"] * ("f00_s0" in rank) + rank[-2:]):
        im = Image.fromarray(strips[n])
        r = report[n]
        ImageDraw.Draw(im).text((6, 2), f"{NAMES[a]} 第{rank.index(n) + 1}名 {n}  總分{r['total']:.2f}  輪廓{r['parts']['silhouette']:.2f} "
                                f"腿{r['parts']['legs']:.2f}（{r['n_legs']}隻） CLIP{r['parts']['clip']:.2f} 乾淨{r['parts']['clean']:.2f}",
                                fill=(200, 0, 0), font=font)
        rows.append(np.asarray(im))
    Image.fromarray(np.concatenate(rows)).save(d / "ranking.png")
    print("pick", rank[0], flush=True)


if __name__ == "__main__":
    main()

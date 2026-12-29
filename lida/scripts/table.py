"""Table of an experiment's results: one row per input x variant, columns from eval/scores.json and stage1.json.

  python scripts/table.py configs/exp/camel_merge.yaml -m gpu9
  python scripts/table.py configs/exp/camel_merge.yaml -m gpu9 --method S1+ARAP --csv out.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from animamimic.pipeline.config import load_yaml  # noqa: E402
from animamimic.pipeline.runner import load_machine  # noqa: E402
from run import machine_path  # noqa: E402

COLUMNS = [("joints", None), ("mask_iou", "↑"), ("ssim", "↑"), ("lpips_alex", "↓"), ("lpips_vgg", "↓"),
           ("stretch_p99_pct", "↓"), ("jitter_pct", "↓")]


def row(folder, method):
    out = {}
    s1 = folder / "stage1.json"
    if s1.exists():
        j = json.load(open(s1))
        out["joints"] = j.get("joints_left")
    sc = folder / "eval" / "scores.json"
    if sc.exists():
        for k, v in json.load(open(sc)).items():
            m, _, name = k.partition("/")
            if m == method:
                out[name] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("-m", "--machine", required=True)
    ap.add_argument("--method", default="S1+ARAP", help="Stage 1 | S1+ARAP | S1+FEM")
    ap.add_argument("--csv")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    root = Path(load_machine(machine_path(args.machine))["work"]).expanduser() / "exp" / cfg["name"]
    rows = []
    for inp in sorted(p for p in root.iterdir() if p.is_dir()):
        for v in sorted(p for p in inp.iterdir() if p.is_symlink()):
            rows.append({"input": inp.name, "variant": v.name, **row(v.resolve(), args.method)})
    keys = ["input", "variant"] + [c for c, _ in COLUMNS if any(c in r for r in rows)]
    keys += sorted({k for r in rows for k in r} - set(keys))
    arrow = dict(COLUMNS)
    print(f"{args.method}  ({root})")
    print("| " + " | ".join(k + (arrow.get(k) or "") for k in keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(f"{r[k]:.4g}" if isinstance(r.get(k), float) else str(r.get(k, "")) for k in keys) + " |")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()

"""Run an experiment config: every variant on every input, sharing identical steps, on the free GPUs.

  python scripts/run.py configs/exp/camel_merge.yaml --machine configs/machines/gpu9.yaml
  python scripts/run.py configs/exp/camel_merge.yaml -m gpu9 --dry                 # what would run, what is cached
  python scripts/run.py configs/exp/camel_merge.yaml -m gpu9 --variants loss --set stage1.merge_eps=0.05
  python scripts/run.py configs/exp/davis.yaml -m gpu9 --inputs rhino --until stage1 --force stage1

Outputs: <work>/steps/<step>-<hash>/ (one folder per distinct step; .log, .step.json) and
<work>/exp/<name>/<input>/<variant> -> the chain's last folder. Tabulate with scripts/table.py.
Runs with any python that has PyYAML; the steps run in the machine config's environments.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from animamimic.pipeline.config import apply_overrides, load_yaml, parse_set  # noqa: E402
from animamimic.pipeline.runner import Runner, load_machine, plan, summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def machine_path(name):
    p = Path(name)
    if p.exists():
        return p
    q = ROOT / "configs" / "machines" / f"{name}.yaml"
    if q.exists():
        return q
    raise SystemExit(f"no machine config {name} (looked for {q})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("-m", "--machine", required=True, help="machine config file, or a name in configs/machines/")
    ap.add_argument("--variants", nargs="*", help="only these variants")
    ap.add_argument("--inputs", nargs="*", help="only these inputs")
    ap.add_argument("--set", nargs="*", default=[], help="overrides for every variant, e.g. stage1.iters=200")
    ap.add_argument("--until", help="stop every chain after this step")
    ap.add_argument("--force", nargs="*", default=[], help="re-run these steps even if cached")
    ap.add_argument("--jobs", type=int, default=None, help="steps at the same time (default: machine's max_jobs or 4)")
    ap.add_argument("--gpus", type=int, nargs="*", help="only these GPU indices")
    ap.add_argument("--dry", action="store_true", help="print the plan and stop")
    args = ap.parse_args()

    cfg = apply_overrides(load_yaml(args.config), parse_set(args.set))
    m = load_machine(machine_path(args.machine))
    chains = plan(cfg, args.variants, args.inputs, args.until)
    r = Runner(cfg, m, jobs=args.jobs or m.get("max_jobs", 4), force=args.force, dry=args.dry,
               gpu_ids=args.gpus or m.get("gpus"), log=lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True))
    r.run(chains)
    text, ok = summary(chains)
    print(text)
    if not args.dry:
        print(f"results: {Path(m['work']).expanduser() / 'exp' / r.exp}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

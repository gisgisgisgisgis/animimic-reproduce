"""Experiment configs: YAML files with inheritance, variants, sweeps and command-line overrides.

An experiment file looks like

    base: ../base.yaml            # inherited; later files win, dicts merge key by key
    name: camel_merge
    inputs:                       # the clips; every variant runs on every input
      camel: {steps: {import: {path: ~/animimic-lida/official-camel/seq}}}
    steps: [import, tet, densify, bake, stage1, arap, eval]
    variants:                     # dotted keys override the merged config for one variant
      unirig:  {densify.mode: none}
      uniform: {densify.mode: uniform}
      loss:    {extends: uniform, stage1.merge_by: loss, stage1.merge_at: 1500}
      motionN: {extends: uniform, stage1.merge_at: 1500, stage1.merge_to: {ref: loss/stage1, key: joints_left}}
    sweep: {stage1.seed: [0, 1, 2]}   # cross product, applied to every variant

The settings of a step live under its name at the top level (`stage1: {iters: 3000}`); an input may override them
under `inputs.<name>.steps.<step>`. A step may appear more than once in `steps` as `name@tag` (e.g. `bake@legfix`):
its settings are those of `name` updated with those of `name@tag`.

{ref: <variant>/<step>, key: <json key>} is a value taken from another variant's step output (its result.json) at run
time; the runner waits for that step.
"""
import copy
import itertools
from pathlib import Path

import yaml


def deep_merge(a, b):
    """b over a; dicts merge recursively, everything else is replaced."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return copy.deepcopy(b)
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if k in out else copy.deepcopy(v)
    return out


def set_dotted(cfg, key, value):
    """cfg['a']['b'] = value for key 'a.b'; a dict value is merged into what is there."""
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        if not isinstance(d.get(p), dict):
            d[p] = {}
        d = d[p]
    last = parts[-1]
    d[last] = deep_merge(d[last], value) if isinstance(value, dict) and isinstance(d.get(last), dict) \
        and not is_ref(value) else copy.deepcopy(value)


def get_dotted(cfg, key, default=None):
    d = cfg
    for p in key.split("."):
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def is_ref(v):
    return isinstance(v, dict) and set(v) == {"ref", "key"}


def apply_overrides(cfg, overrides):
    cfg = copy.deepcopy(cfg)
    for k, v in overrides.items():
        set_dotted(cfg, k, v)
    return cfg


def parse_set(items):
    """['stage1.iters=100', 'densify.mode=uniform'] -> dict; values are parsed as YAML (numbers, lists, null)."""
    out = {}
    for s in items or []:
        if "=" not in s:
            raise SystemExit(f"--set expects key=value, got {s!r}")
        k, v = s.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def load_yaml(path):
    """Load a config file and the chain of files it names as `base` (a path or a list of paths)."""
    path = Path(path).expanduser().resolve()
    data = yaml.safe_load(path.read_text()) or {}
    bases = data.pop("base", None) or []
    if isinstance(bases, str):
        bases = [bases]
    merged = {}
    for b in bases:
        merged = deep_merge(merged, load_yaml(path.parent / b))
    return deep_merge(merged, data)


def expand_variants(cfg):
    """[(variant name, overrides dict)], with `extends` resolved and the sweep applied."""
    raw = cfg.get("variants") or {"default": {}}
    resolved = {}

    def resolve(name, seen=()):
        if name in resolved:
            return resolved[name]
        if name in seen:
            raise SystemExit(f"variants extend each other in a loop: {' -> '.join(seen + (name,))}")
        if name not in raw:
            raise SystemExit(f"unknown variant {name!r} (have {sorted(raw)})")
        own = dict(raw[name] or {})
        parent = own.pop("extends", None)
        out = dict(resolve(parent, seen + (name,))) if parent else {}
        out.update(own)
        resolved[name] = out
        return out

    for n in raw:
        resolve(n)
    sweep = cfg.get("sweep") or {}
    if not sweep:
        return list(resolved.items())
    keys = list(sweep)
    out = []
    for n, ov in resolved.items():
        for combo in itertools.product(*(sweep[k] for k in keys)):
            tag = ",".join(f"{k.split('.')[-1]}={v}" for k, v in zip(keys, combo))
            out.append((f"{n}[{tag}]", {**ov, **dict(zip(keys, combo))}))
    return out


def step_settings(cfg, input_cfg, step_id):
    """Settings of one step occurrence: `name` updated with `name@tag`, then the input's own overrides."""
    name = step_id.split("@")[0]
    s = {}
    for src in (cfg, (input_cfg or {}).get("steps", {})):
        s = deep_merge(s, src.get(name) or {})
        if step_id != name:
            s = deep_merge(s, src.get(step_id) or {})
    return s

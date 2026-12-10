"""Pick a rig among UniRig seeds (scripts/davis/rig_of_n.sh): it must pass rig_check.validate; among those that pass,
the most even legs win (pair length ratios and leg skin sizes). The current rig (data/davis_bon_<a>) is candidate "cur".

  python scripts/davis/rig_pick.py <animal> [bon|af]     -> outputs/davis/rig_of_n[_af]/<animal>/pick.json
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/davis")]
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from rig_check import validate  # noqa: E402


def load(path, dev):
    g = RiggedGLB(path)
    return SimpleNamespace(mesh=g.mesh().to(dev), rig=g.rig().to(dev))


def unevenness(q, r):
    J = q.rig.joints.cpu().numpy()
    L = [np.linalg.norm(np.diff(J[c], axis=0), axis=1).sum() for c in r["limbs"]]
    pair = np.mean([max(L[a], L[b]) / min(L[a], L[b]) - 1 for a, b in r["pairs"]])
    own = np.array(r["skin_verts"], float)
    return float(pair + own.std() / own.mean())


def main():
    a = sys.argv[1]
    v = sys.argv[2] if len(sys.argv) > 2 else "bon"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    O = ROOT / ("outputs/davis/rig_of_n" + ("" if v == "bon" else f"_{v}") + f"/{a}")
    cands = {"cur": ROOT / f"data/davis_{v}_{a}/rigged.glb"} | {p.parent.name: p for p in sorted(O.glob("s*/rigged.glb"))}
    res = {}
    for name, p in cands.items():
        q = load(p, dev)
        r = validate(q)
        res[name] = {"ok": r["ok"], "why": r["why"], "legs": len(r["limbs"]), "joints": int(q.rig.num_joints)}
        if r["ok"]:
            res[name]["uneven"] = round(unevenness(q, r), 4)
        print(a, name, res[name], flush=True)
    ok = [n for n in res if res[n]["ok"]]
    best = "cur" if res["cur"]["ok"] else (min(ok, key=lambda n: res[n]["uneven"]) if ok else None)
    json.dump({"pick": best, "path": str(cands[best]) if best else None, "candidates": res}, open(O / "pick.json", "w"), indent=1)
    print(a, "pick:", best)


if __name__ == "__main__":
    main()

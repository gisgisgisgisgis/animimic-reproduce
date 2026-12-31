"""Is it the place that helps, or just one more joint? Same video, same fit, only the added joint differs:

    orig          the rig as it came, fitted for as long as the others
    grown         the first joint of loop.py
    rand1..rand3  a joint with as much skin as the grown one, at a random place away from the mouth (control)
    hand          the jaw joint and skin of the hand-made rig (reference)

    .venv/bin/python grow_from_residual/compare.py --seq ... --rig ... --tracks ... --hand_rig ... --out <the --out of loop.py> [--only orig hand]

Writes compare_<variant>.json into --out.
"""
import json

import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra

from grow import parent_of
from loop import arguments, rounded, scores, true_surface
from mouth import Mouth
from patches import edge_graph
from resfit import Data, fit

VARIANTS = ("orig", "grown", "rand1", "rand2", "rand3", "hand")


def random_joint(D, M, mouth, size, seed):
    """A round patch of `size` vertices' worth of skin, at least 25% of the body length away from the jaw."""
    rng = np.random.default_rng(seed)
    far = np.linalg.norm(D.V - mouth.jaw_joint, axis=1) > 0.25
    centre = rng.choice([x for x in np.unique(D.tri.numpy()) if far[x]])
    d = dijkstra(edge_graph(D), indices=centre)
    radius = np.sort(d)[int(size)]
    m = np.clip((radius * 1.15 - d) / (0.3 * radius), 0, 1).astype(np.float32)
    rim = (m > 0.2) & (m < 0.8)
    return M.add("rand", parent_of(M.parents, (M.W * m[:, None]).sum(0)), D.V[rim].mean(0), m)


def main():
    p = arguments(__doc__)
    p.add_argument("--only", nargs="+", choices=VARIANTS, default=VARIANTS)
    a = p.parse_args()
    if a.hand_rig is None:
        p.error("compare.py needs --hand_rig")
    D = Data(a.seq, a.rig, a.tracks)
    mouth = Mouth(D, a.hand_rig)
    truth = true_surface(a.seq, mouth)
    first, one = (torch.load(a.out / f"step{i}.pt", weights_only=False) for i in (0, 1))
    M, new = first["M"], one["M"]
    parent, m = new.parents[-1], new.W[:, -1]
    for name in a.only:
        if name == "grown":
            N, init = new, one["f"]
        else:
            init = first["f"]
            N = M if name == "orig" else (M.add("hand_jaw", parent, mouth.jaw_joint, mouth.jaw_skin) if name == "hand"
                                          else random_joint(D, M, mouth, m.sum(), int(name[4:])))
        out = dict(variant=name) | scores(D, N, fit(D, N, 900, init=init), mouth, truth)
        (a.out / f"compare_{name}.json").write_text(json.dumps(out, indent=1))
        print(rounded(out), flush=True)


if __name__ == "__main__":
    main()

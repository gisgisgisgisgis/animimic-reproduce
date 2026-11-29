"""Why does Young's modulus E barely change Stage 2's result? (2026-11-26 meeting question)

Same setup as run_stage2 (pins = 4 nodes of the tet nearest each joint, driven by Stage 1's joint transforms,
Newton started from the skinned pose, no gravity), simulated once per variant, no optimization:

  A. E sweep at our density (rho = 1000): where does E start to matter?
  B. Scaling: (E, rho) and (100 E, 100 rho) -> identical? (only E / rho can matter without external forces)
  C. Quasi-static limit: rho -> 0 (no inertia). Then E cannot matter at all.
  D. Gravity added: sag ~ rho g / E, so E should now change the shape.
  E. Spatially varying E: a random per-joint-region pattern (1 decade spread) vs uniform, and the same pattern
     scaled x100. The pattern should matter; its overall scale should not.

Writes <out>/e_identifiability.json. Usage:
  python tests/e_identifiability.py --seq data/paper_cat --stage1 outputs/paper_cat_sharp_rigid/stage1.npz \
      --skin_smooth 30 --fps 6.2 --out outputs/paper_cat_sharp_rigid/e_ident
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.fem import TetFEM, lame  # noqa: E402
from animamimic.rig import Rig, forward_kinematics, linear_blend_skinning  # noqa: E402
from animamimic.sequence import load_sequence  # noqa: E402


def simulate(fem, x0, E, pinned_idx, traj, h, guess, gravity=None, rel_tol=1e-4, max_newton=30):
    """TetFEM.simulate with an optional uniform body force: x~ = x + h v + h^2 g."""
    mu, lam = lame(E, fem.nu)
    free = torch.ones_like(fem.X)
    free[pinned_idx] = 0.0
    xs, x, v = [x0], x0, torch.zeros_like(x0)
    for n in range(traj.shape[0] - 1):
        x_tilde = x + h * v
        if gravity is not None:
            x_tilde = x_tilde + h * h * gravity
        g0 = guess[n + 1].clone()
        g0[pinned_idx] = traj[n + 1]
        x_next = fem.solve_step(g0, x_tilde, mu, lam, free, h, rel_tol=rel_tol, max_newton=max_newton,
                                tol=0.0 if rel_tol < 1e-6 else 1e-7, cg_iters=2000 if rel_tol < 1e-6 else 300)
        v = (x_next - x) / h
        x = x_next
        xs.append(x)
    return torch.stack(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--skin_smooth", type=int, default=0)
    ap.add_argument("--fps", type=float, default=6.2)
    ap.add_argument("--substeps", type=int, default=2)
    ap.add_argument("--nu", type=float, default=0.4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="first 8 frames only")
    ap.add_argument("--rel_tol", type=float, default=1e-4, help="Newton stop: residual drop (Stage 2 uses 1e-4)")
    ap.add_argument("--max_newton", type=int, default=30)
    ap.add_argument("--only_pattern", action="store_true", help="only the spatially varying E checks")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    dev = torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seq = load_sequence(args.seq, dev, 64, args.skin_smooth)
    tet = np.load(Path(args.seq) / "tet.npz")
    tet_verts, tets = tet["verts"], tet["tets"]
    s1 = np.load(args.stage1)
    A_r, A_t = forward_kinematics(seq.rig, torch.from_numpy(s1["r6d"]), torch.from_numpy(s1["t"]))
    if args.quick:
        A_r, A_t = A_r[:8], A_t[:8]
    rig = seq.rig

    surface = seq.mesh.verts.cpu().numpy()
    near = torch.from_numpy(cKDTree(surface).query(tet_verts)[1])
    tet_rig = Rig(rig.joints, rig.parents, rig.skin_idx[near], rig.skin_w[near])
    X32 = torch.as_tensor(tet_verts, dtype=torch.float32)
    lbs = torch.stack([linear_blend_skinning(tet_rig, X32, A_r[t], A_t[t]) for t in range(A_r.shape[0])]).double()

    fem = TetFEM(tet_verts, tets, 1000.0, args.nu, dev)
    tets_np = fem.tets.numpy()
    centroids = tet_verts[tets_np].mean(1)
    joints = rig.joints.cpu().numpy()
    near_tet = cKDTree(centroids).query(joints)[1]
    pinned, joint_of_pin = [], []
    for j, tt in enumerate(near_tet):
        for node in tets_np[tt]:
            if node not in pinned:
                pinned.append(int(node))
                joint_of_pin.append(j)
    pinned_idx = torch.tensor(pinned)
    jp = torch.tensor(joint_of_pin)
    frames_pin = ((A_r[:, jp] @ X32[pinned_idx][..., None])[..., 0] + A_t[:, jp]).double()
    S = args.substeps
    u = torch.linspace(0.0, 1.0, S + 1, dtype=torch.float64)[:-1][:, None, None]
    interp = lambda a: torch.cat([(1 - u) * a[t][None] + u * a[t + 1][None] for t in range(a.shape[0] - 1)] + [a[-1][None]])
    traj, guess = interp(frames_pin), interp(lbs)
    h = 1.0 / (args.fps * S)
    x0 = lbs[0]
    size = float(np.linalg.norm(tet_verts.max(0) - tet_verts.min(0)))
    cluster = np.unique(cKDTree(joints).query(centroids)[1], return_inverse=True)[1]
    n_tet = len(tets_np)

    # Inertia vs stiffness per node at rho = 1000, E = 1: kappa(E) = (m / h^2) / k_E = ratio1 / E
    mu1, lam1 = lame(torch.ones(n_tet, dtype=torch.float64), args.nu)
    stiff1 = fem._diag(mu1, lam1, torch.zeros(fem.num_nodes, 1, dtype=torch.float64))[:, 0]
    ratio1 = float(torch.median((fem.mass / h ** 2) / stiff1))
    pin_spacing = float(np.median(cKDTree(joints).query(joints, k=2)[0][:, 1]))
    info = {"nodes": fem.num_nodes, "tets": n_tet, "pinned": len(pinned), "frames": int(A_r.shape[0]),
            "h": h, "size": size, "nu": args.nu, "pin_spacing": pin_spacing,
            "inertia_over_stiffness_at_rho1000_E1": ratio1}
    print(info, flush=True)

    def run(name, E_val, rho, gravity=None):
        fem.mass = fem._assemble_scalar((fem.vol * rho / 4.0)[:, None].repeat(1, 4))
        E = torch.as_tensor(E_val, dtype=torch.float64)
        E = E.expand(n_tet).clone() if E.ndim == 0 else E
        t0 = time.time()
        xs = simulate(fem, x0, E, pinned_idx, traj, h, guess, gravity, args.rel_tol, args.max_newton)[::S]
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)
        return xs

    def dist(a, b):  # mean node distance over all frames, % of model size
        return float((a - b).norm(dim=-1).mean() / size * 100)

    def maxdist(a, b):
        return float((a - b).norm(dim=-1).amax() / size * 100)

    res = {"info": {**info, "rel_tol": args.rel_tol, "max_newton": args.max_newton}, "rows": []}
    lbs_f = lbs
    if args.only_pattern:
        return pattern_only(res, run, dist, maxdist, cluster, out)
    ref = run("E=1e5 rho=1000 (our default)", 1e5, 1000.0)
    static = run("quasi-static rho=1e-6", 1e5, 1e-6)
    static_E = run("quasi-static rho=1e-6, E=1e8", 1e8, 1e-6)
    res["static"] = {"ref_vs_static": dist(ref, static), "static_E1e5_vs_E1e8": dist(static, static_E),
                     "static_E1e5_vs_E1e8_max": maxdist(static, static_E), "ref_vs_lbs": dist(ref, lbs_f)}
    for E_val in [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]:
        xs = ref if E_val == 1e5 else run(f"E={E_val:g} rho=1000", E_val, 1000.0)
        kappa = ratio1 / E_val
        res["rows"].append({"E": E_val, "E_over_rho": E_val / 1000.0, "kappa": kappa,
                            "vs_static": dist(xs, static), "vs_static_max": maxdist(xs, static),
                            "vs_ref": dist(xs, ref), "vs_lbs": dist(xs, lbs_f)})
        json.dump(res, open(out / "e_identifiability.json", "w"), indent=2)
    scaled = run("E=1e7 rho=1e5 (both x100)", 1e7, 1e5)
    res["scaling"] = {"E1e5_rho1e3_vs_E1e7_rho1e5": dist(ref, scaled), "max": maxdist(ref, scaled)}
    json.dump(res, open(out / "e_identifiability.json", "w"), indent=2)

    # gravity along the model's -y (up axis of the rest mesh); 9.8 units/s^2 with the model ~1 unit long
    g = torch.zeros_like(x0)
    g[:, 1] = -9.8
    res["gravity"] = []
    for E_val in [1e4, 1e5, 1e6]:
        xs_g = run(f"gravity E={E_val:g}", E_val, 1000.0, g)
        xs_0 = ref if E_val == 1e5 else run(f"no gravity E={E_val:g}", E_val, 1000.0)
        res["gravity"].append({"E": E_val, "sag_mean": dist(xs_g, xs_0), "sag_max": maxdist(xs_g, xs_0)})
        json.dump(res, open(out / "e_identifiability.json", "w"), indent=2)

    rng = np.random.default_rng(0)
    pattern = 10.0 ** rng.uniform(-0.5, 0.5, cluster.max() + 1)
    E_pat = torch.from_numpy(1e5 * pattern[cluster])
    het = run("random per-region E (1 decade)", E_pat, 1000.0)
    het100 = run("same pattern x100", E_pat * 100, 1000.0)
    het_s = run("pattern, quasi-static", E_pat, 1e-6)
    het100_s = run("pattern x100, quasi-static", E_pat * 100, 1e-6)
    res["pattern"] = {"pattern_vs_uniform": dist(het, ref), "pattern_vs_uniform_max": maxdist(het, ref),
                      "pattern_vs_pattern_x100": dist(het, het100),
                      "static_pattern_vs_static_uniform": dist(het_s, static),
                      "static_pattern_vs_pattern_x100": dist(het_s, het100_s)}
    json.dump(res, open(out / "e_identifiability.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


def pattern_only(res, run, dist, maxdist, cluster, out):
    rng = np.random.default_rng(0)
    pattern = 10.0 ** rng.uniform(-0.5, 0.5, cluster.max() + 1)
    E_pat = torch.from_numpy(1e5 * pattern[cluster])
    uni_s, uni8_s = run("uniform, quasi-static", 1e5, 1e-6), run("uniform x1000, quasi-static", 1e8, 1e-6)
    het_s, het100_s = run("pattern, quasi-static", E_pat, 1e-6), run("pattern x100, quasi-static", E_pat * 100, 1e-6)
    res["pattern"] = {"static_uniform_vs_uniform_x1000": dist(uni_s, uni8_s),
                      "static_pattern_vs_static_uniform": dist(het_s, uni_s),
                      "static_pattern_vs_static_uniform_max": maxdist(het_s, uni_s),
                      "static_pattern_vs_pattern_x100": dist(het_s, het100_s),
                      "static_pattern_vs_pattern_x100_max": maxdist(het_s, het100_s)}
    json.dump(res, open(out / "e_identifiability_pattern.json", "w"), indent=2)
    print(json.dumps(res["pattern"], indent=2))


if __name__ == "__main__":
    main()

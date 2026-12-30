"""Run Stage 1, and optionally Stage 2, on one prepared sequence. CUDA is the default target."""
import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from animamimic.device import pick_device  # noqa: E402
from animamimic.render import build_renderer, render_in_chunks  # noqa: E402
from animamimic.rig import forward_kinematics  # noqa: E402
from animamimic.sequence import load_sequence  # noqa: E402
from animamimic.stage1 import Stage1Config, run_stage1  # noqa: E402
from animamimic.stage2 import Stage2Config, run_stage2  # noqa: E402


def save_preview(seq, verts, device, backend, path, sigma=1e-4):
    rgb, mask = render_in_chunks(build_renderer(seq.mesh, seq.camera, device, backend, sigma), verts)
    if rgb is None:
        rgb = mask[..., None].repeat(1, 1, 1, 3)
    side = np.concatenate([(seq.rgb.cpu().numpy() * 255).astype(np.uint8), (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)], axis=2)
    imageio.mimsave(path, list(side), fps=12, macro_block_size=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--image_size", type=int, default=None, help="optimize at a lower resolution than the frames")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch_frames", type=int, default=4)
    ap.add_argument("--stage2", action="store_true")
    ap.add_argument("--stage2_iters", type=int, nargs="*", default=[30, 30])
    ap.add_argument("--stage2_E", default=None, help="stage2.npz whose moduli to simulate with, without optimizing")
    ap.add_argument("--fps", type=float, default=24.0,
                    help="frame rate of the loaded frames: (frames - 1) / clip seconds; 6.2 for 32 frames of a 121-frame 24 fps clip")
    ap.add_argument("--depth_norm", default="first_frame", choices=["first_frame", "per_frame"])
    ap.add_argument("--w_depth", type=float, default=1.0)
    ap.add_argument("--depth_mode", default="points", choices=["points", "mean"],
                    help="points: paper Eq. 8 on every tracked point. mean: only each frame's mean depth (not in the paper)")
    ap.add_argument("--w_reg", type=float, default=Stage1Config.w_reg, help="weight of the Eq. 9 pose limits")
    ap.add_argument("--trans_max", type=float, default=Stage1Config.trans_max, help="Eq. 9 limit on non-root joint translation, per axis")
    ap.add_argument("--skin_smooth", type=int, default=0, help="Laplacian smoothing steps on UniRig's skin weights; 0 = off")
    ap.add_argument("--stage1_from", default=None, help="skip Stage 1 and load this stage1.npz")
    ap.add_argument("--sigma", type=float, default=Stage1Config.sigma,
                    help="rasterizer edge softness for L_rgb/L_mask; 1e-4 blurs edges by ~4 px at 256 px")
    ap.add_argument("--w_rigid", type=float, default=Stage1Config.w_rigid,
                    help="edge-length rigidity weight; 0 = off (the paper has no such term)")
    ap.add_argument("--merge_at", type=int, default=-1, help="iteration at which to merge joints into their parents; -1 = off")
    ap.add_argument("--merge_to", type=int, default=0, help="merge until this many joints are left")
    ap.add_argument("--merge_tol", type=float, default=0.0,
                    help="stop merging when the next merge would move the surface this far (normalized units); 0 = no limit")
    ap.add_argument("--merge_by", default="motion", choices=["none", "motion", "loss", "growcut"],
                    help="rig controller (animamimic/rigctl.py). motion: one merge at --merge_at by surface motion. "
                    "loss: rounds that cut by the rise of the video loss. growcut: rounds that cut by the video loss "
                    "and grow frozen joints back by its gradient")
    ap.add_argument("--merge_eps", type=float, default=Stage1Config.merge_eps,
                    help="loss merge: a joint may merge if the video loss rises by less than this fraction of the reference")
    ap.add_argument("--merge_eps_total", type=float, default=Stage1Config.merge_eps_total,
                    help="loss merge: roll back the last round and stop if the refitted loss exceeds this fraction")
    ap.add_argument("--merge_refit", type=int, default=Stage1Config.merge_refit, help="loss merge: iterations between rounds")
    ap.add_argument("--merge_batch", type=float, default=Stage1Config.merge_batch,
                    help="loss merge: at most this fraction of the live joints per round")
    ap.add_argument("--merge_topk", type=int, default=Stage1Config.merge_topk,
                    help="loss merge: a joint's cost is the mean rise over its k worst frames")
    for k in ("grow_from", "grow_batch", "grow_tau", "grow_rounds", "grow_patience"):
        d = getattr(Stage1Config, k)
        ap.add_argument(f"--{k}", type=type(d), default=d, help="growcut: see Stage1Config")
    ap.add_argument("--w_focus", type=float, default=Stage1Config.w_focus, help="weight of the focus-region term")
    ap.add_argument("--focus", default=None, help="focus npz (map: (T, H, W)); default with --w_focus > 0: the last "
                    "errgrow round's <seq>/grow/g<n>_focus.npz")
    ap.add_argument("--learn_skin", default=Stage1Config.learn_skin, choices=["none", "grown"],
                    help="learn the skin weights of these joints near where they act (animamimic/skinlearn.py)")
    ap.add_argument("--skin_radius", type=float, default=Stage1Config.skin_radius)
    ap.add_argument("--skin_lr", type=float, default=Stage1Config.skin_lr)
    ap.add_argument("--w_skin_smooth", type=float, default=Stage1Config.w_skin_smooth)
    ap.add_argument("--merge_cost", default=Stage1Config.merge_cost, choices=["global", "local"])
    ap.add_argument("--merge_eps_local", type=float, default=Stage1Config.merge_eps_local,
                    help="merge_cost local: cut a joint when its freezing raises the error where it acts by less")
    ap.add_argument("--leg_hinge", action="store_true",
                    help="not in the paper: hold the leg joints to front-back swings (animamimic/legs.py)")
    ap.add_argument("--seed", type=int, default=0, help="torch seed for Stage 1's frame batches")
    ap.add_argument("--leg_belly", type=float, default=Stage1Config.leg_belly,
                    help="where the legs start, as a fraction of the mesh's image height from the top")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seq = load_sequence(args.seq, device, args.image_size, args.skin_smooth)
    print(f"{seq.num_frames} frames, {seq.mesh.verts.shape[0]} vertices, {seq.rig.num_joints} joints, "
          f"{seq.tracks.face.shape[0]} tracks, skin_smooth={args.skin_smooth}")

    if args.stage1_from:
        saved = Path(args.stage1_from).with_name("stage1.json")
        if saved.exists():
            used = json.load(open(saved)).get("skin_smooth", 0)
            if used != args.skin_smooth:
                raise SystemExit(f"{args.stage1_from} was fitted with --skin_smooth {used}; pass the same value.")
        data = np.load(args.stage1_from)
        r6d, t = torch.from_numpy(data["r6d"]).to(device), torch.from_numpy(data["t"]).to(device)
        A_r, A_t = forward_kinematics(seq.rig, r6d, t)
        res1 = {"A_r": A_r, "A_t": A_t, "verts": torch.from_numpy(data["verts"]).to(device)}
    else:
        cfg1 = Stage1Config(iters=args.iters, batch_frames=args.batch_frames, depth_norm=args.depth_norm, w_depth=args.w_depth, depth_mode=args.depth_mode,
                            w_reg=args.w_reg, trans_max=args.trans_max, sigma=args.sigma, w_rigid=args.w_rigid,
                            merge_at=args.merge_at, merge_to=args.merge_to, merge_tol=args.merge_tol,
                            merge_by=args.merge_by, merge_eps=args.merge_eps, merge_eps_total=args.merge_eps_total,
                            merge_refit=args.merge_refit, merge_batch=args.merge_batch, merge_topk=args.merge_topk,
                            grow_from=args.grow_from, grow_batch=args.grow_batch, grow_tau=args.grow_tau,
                            grow_rounds=args.grow_rounds, grow_patience=args.grow_patience,
                            leg_hinge=args.leg_hinge, leg_belly=args.leg_belly, w_focus=args.w_focus,
                            merge_cost=args.merge_cost, merge_eps_local=args.merge_eps_local,
                            learn_skin=args.learn_skin, skin_radius=args.skin_radius, skin_lr=args.skin_lr,
                            w_skin_smooth=args.w_skin_smooth)
        focus = load_focus(args, seq, device) if args.w_focus > 0 else None
        res1 = run_stage1(seq, cfg1, device, args.backend, focus=focus)
        np.savez(out / "stage1.npz", r6d=res1["r6d"].cpu().numpy(), t=res1["t"].cpu().numpy(), verts=res1["verts"].cpu().numpy(),
                 frozen=res1["frozen"].numpy(),
                 **({} if res1["skin"] is None else {"skin_idx": res1["skin"]["idx"].numpy(),
                                                     "skin_w": res1["skin"]["w"].numpy().astype(np.float32)}))
        json.dump({"history": res1["history"], "config": res1["config"], "skin_smooth": args.skin_smooth,
                   "joints_left": int((~res1["frozen"]).sum()), "merge_order": res1["merge_order"],
                   "merge_drift": res1["merge_drift"],
                   "merge_rounds": res1["merge_rounds"], "merge_ref_loss": res1["merge_ref_loss"],
                   "iters_run": res1["iters_run"], "learned_skin": None if res1["skin"] is None else res1["skin"]["report"], "hinge_joints": res1["hinge_joints"],
                   "hinge_axis": res1["hinge_axis"], "hinge_max_out_of_plane_deg": res1["hinge_max_out_of_plane_deg"]},
                  open(out / "stage1.json", "w"), indent=2)
        save_preview(seq, res1["verts"], device, args.backend, out / "stage1_vs_video.mp4", args.sigma)

    if args.stage2:
        tet = np.load(Path(args.seq) / "tet.npz")
        cfg = Stage2Config(iters_per_level=args.stage2_iters, fps=args.fps, batch_frames=args.batch_frames,
                           depth_norm=args.depth_norm, w_depth=args.w_depth, sigma=args.sigma)
        E_fixed = np.load(args.stage2_E)["E"] if args.stage2_E else None
        if E_fixed is not None:
            cfg.iters_per_level = []
        res2 = run_stage2(seq, res1, tet["verts"], tet["tets"], cfg, device, args.backend, E_fixed=E_fixed)
        np.savez(out / "stage2.npz", E=res2["E"].cpu().numpy(), cluster=res2["cluster"], verts=res2["verts"].cpu().numpy(),
                 tet_x=res2["tet_x"].numpy())
        json.dump({"history": res2["history"], "config": res2["config"], "E_from": args.stage2_E}, open(out / "stage2.json", "w"), indent=2)
        save_preview(seq, res2["verts"], device, args.backend, out / "stage2_vs_video.mp4", args.sigma)


def load_focus(args, seq, device):
    import torch.nn.functional as F
    path = args.focus
    if path is None:
        rounds = [f for f in (Path(args.seq) / "grow").glob("g*_focus.npz") if f.stem[1:-6].isdigit()]
        if not rounds:
            raise SystemExit("--w_focus > 0 but no --focus and no grow/g<n>_focus.npz in the sequence")
        path = max(rounds, key=lambda f: int(f.stem[1:-6]))
    m = torch.from_numpy(np.load(path)["map"]).float().to(device)
    if m.shape[0] != seq.num_frames:
        raise SystemExit(f"{path}: {m.shape[0]} frames, the sequence has {seq.num_frames}")
    size = seq.camera.image_size
    if m.shape[-1] != size:
        m = F.interpolate(m[:, None], size=(size, size), mode="nearest")[:, 0]
    print(f"focus: {path}, {float(m.flatten(1).sum(1).mean()):.0f} pixels per frame")
    return m


if __name__ == "__main__":
    main()

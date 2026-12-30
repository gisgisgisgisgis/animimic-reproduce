"""Scores inside the regions the rig was grown for: did the parts the baseline could not move get closer to the video?

Whole-frame scores barely move when only an ear or a jaw changes (the dog's ears: SSIM 0.913 -> 0.915). This scores
each fit only inside the regions errgrow grew bones for (grow/g<n>_focus.npz: the surface vertices of those regions),
and outside them, to check that nothing else got worse.

The region of a frame is the same for every fit compared: the pixels where a face with a region vertex is visible at
ANY of the fits' poses, dilated by `--dilate` x image size (so it covers where the part is in the video too, e.g. an
ear hanging down while the baseline's sticks out). Each connected piece of the region surface is also scored alone
(a part), named after the grown joint nearest to it.

Scores per frame, then the mean over the frames where the region is not empty:
  rgb_l1   mean |render - video| colour (0-1, channel mean) over the region pixels (video composited on white)
  iou      silhouette IoU restricted to the region: |A & M & R| / |(A | M) & R|
  lpips    LPIPS (AlexNet) of the region's bounding box, pixels outside the region set to white in both, at 128 px

  python scripts/region_metrics.py --seq <grown errgrow/stage1 dir> --runs base=<dir>/stage1_arap.npz \
      g1s=<dir>/stage1_arap.npz --out region.json
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from animamimic.baked import load_baked_mesh  # noqa: E402
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.render import RasterRenderer, render_in_chunks  # noqa: E402
from grow_from_error import focus_map, weld  # noqa: E402


def parts(focus, verts, faces, min_verts):
    """Connected pieces (over welded seams) of the focus vertices, largest first, each at least min_verts."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    w = weld(verts)
    n = w.max() + 1
    on = np.zeros(n, bool)
    np.logical_or.at(on, w, focus)
    f = w[faces]
    ed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    ed = ed[on[ed[:, 0]] & on[ed[:, 1]]]
    _, lab = connected_components(coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), shape=(n, n)), directed=False)
    lab = lab[w]
    out = [(lab == c) & focus for c in np.unique(lab[focus])]
    out = [m for m in out if m.sum() >= min_verts]
    return sorted(out, key=lambda m: -m.sum())


def frame_scores(rgb, alpha, video, mask, region, net, dev):
    """Per-frame scores inside `region` (T, S, S bool); NaN where the region is empty."""
    T = rgb.shape[0]
    out = {"rgb_l1": np.full(T, np.nan), "iou": np.full(T, np.nan), "lpips": np.full(T, np.nan)}
    for t in range(T):
        R = region[t]
        if R.sum() < 16:
            continue
        out["rgb_l1"][t] = np.abs(rgb[t] - video[t]).mean(-1)[R].mean()
        a, m = alpha[t] & R, mask[t] & R
        out["iou"][t] = (a & m).sum() / max((a | m).sum(), 1)
        ys, xs = np.where(R)
        y0, y1 = max(ys.min() - 8, 0), min(ys.max() + 9, R.shape[0])
        x0, x1 = max(xs.min() - 8, 0), min(xs.max() + 9, R.shape[1])
        crop = lambda im: np.where(R[y0:y1, x0:x1, None], im[y0:y1, x0:x1], 1.0)  # noqa: E731
        ten = lambda im: F.interpolate(torch.from_numpy(crop(im)).permute(2, 0, 1)[None].float().to(dev) * 2 - 1,  # noqa: E731
                                       size=(128, 128), mode="bilinear", align_corners=False)
        with torch.no_grad():
            out["lpips"][t] = float(net(ten(rgb[t]), ten(video[t])))
    return out


def mean(x):
    x = x[~np.isnan(x)]
    return round(float(x.mean()), 4) if len(x) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="the grown run's folder: rigged.glb, camera.json, frames, masks, grow/")
    ap.add_argument("--runs", nargs="+", required=True, help="name=path to an npz with verts (T, V, 3); same mesh")
    ap.add_argument("--focus", default=None, help="default: the last <seq>/grow/g<n>_focus.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--dilate", type=float, default=1 / 48, help="region dilation, fraction of the image size")
    ap.add_argument("--min_part", type=int, default=200, help="smallest part (surface vertices) scored alone")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    S, seq = args.size, Path(args.seq)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fpath = Path(args.focus) if args.focus else sorted((seq / "grow").glob("g*_focus.npz"),
                                                       key=lambda p: int(p.name[1:].split("_")[0]))[-1]
    focus = np.load(fpath)["verts"].astype(bool)
    runs = {}
    for r in args.runs:
        name, path = r.split("=", 1)
        runs[name] = torch.from_numpy(np.load(path)["verts"]).float()

    glb = RiggedGLB(seq / "rigged.glb")
    rig_mesh, rig = glb.mesh(), glb.rig()
    V = rig_mesh.verts.shape[0]
    for n, v in runs.items():
        if v.shape[1] != V or len(focus) != V:
            raise SystemExit(f"{n}: {v.shape[1]} vertices, the mesh has {V}, the focus mask {len(focus)}")

    load = lambda f, mode: Image.open(f).convert(mode).resize((S, S), Image.LANCZOS if mode == "RGB" else Image.NEAREST)  # noqa: E731
    video = np.stack([np.asarray(load(f, "RGB")) for f in sorted((seq / "frames").glob("*.png"))]).astype(np.float32) / 255
    mask = np.stack([np.asarray(load(f, "L")) > 127 for f in sorted((seq / "masks").glob("*.png"))])
    video = np.where(mask[..., None], video, 1.0)

    # regions: rasterize at the camera's own size (as errgrow does), then down to S
    small = SimpleNamespace(mesh=rig_mesh, camera=Camera.from_json(seq / "camera.json", "cpu"))
    cam_size = small.camera.image_size

    def region_of(fv):
        m = None
        for v in runs.values():
            r = focus_map(small, v, fv, args.dilate)
            m = r if m is None else m | r
        m = torch.from_numpy(m)[:, None].float()
        return (F.interpolate(m, size=(S, S), mode="nearest")[:, 0] > 0).numpy() if cam_size != S else m[:, 0].numpy() > 0

    pieces = parts(focus, rig_mesh.verts.numpy(), rig_mesh.faces.numpy(), args.min_part)
    grown = [i for i, n in enumerate(rig.names or []) if n.startswith("grow_")]
    named = {}
    for m in pieces:
        c = rig_mesh.verts.numpy()[m].mean(0)
        if grown:
            j = min(grown, key=lambda i: np.linalg.norm(rig.joints[i].numpy() - c))
            p = rig.parents[j]
            key = f"{rig.names[j]} ({rig.names[p] if p >= 0 else 'root'})"
        else:
            key = f"part{len(named)}"
        while key in named:
            key += "'"
        named[key] = m
    regions = {"all": region_of(focus), **{k: region_of(m) for k, m in named.items()}}
    regions["outside"] = ~regions["all"]

    if (seq / "texture_baked.npz").exists():
        mesh, src = load_baked_mesh(seq)
    else:
        mesh, src = rig_mesh, None
    cam = Camera.from_json(seq / "camera.json", dev)
    cam.image_size = S
    net = lpips.LPIPS(net="alex", verbose=False).to(dev)
    report = {"focus": str(fpath), "focus_verts": int(focus.sum()),
              "parts": {k: int(m.sum()) for k, m in named.items()},
              "region_px_per_frame": {k: round(float(r.sum((1, 2)).mean()), 1) for k, r in regions.items()},
              "scores": {}}
    for name, v in runs.items():
        vr = v[:, src] if src is not None else v
        rgb, alpha = [x.cpu() for x in render_in_chunks(RasterRenderer(mesh, cam, dev, sigma=1e-6), vr.to(dev))]
        rgb, alpha = rgb.clamp(0, 1).numpy(), alpha.numpy() > 0.5
        alpha = alpha[..., 0] if alpha.ndim == 4 else alpha
        report["scores"][name] = {k: {m: mean(x) for m, x in frame_scores(rgb, alpha, video, mask, r, net, dev).items()}
                                  for k, r in regions.items()}
        print(name, json.dumps(report["scores"][name], ensure_ascii=False), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

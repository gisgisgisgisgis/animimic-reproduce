"""Score several results of one sequence in one process, with one loaded LPIPS model, so every row is measured by
exactly the same network. Same scoring as tests/compare_with_paper.py (input view, render over white, SSIM and LPIPS on full
frames, mask IoU against the sequence masks); the camel numbers so far used --texture baked --size 512 --sigma 1e-6. Writes the md5 of the LPIPS
network's weights into the report, so two reports can be checked for using the same model.

  python tests/rescore_same_model.py --seq data/real_camel --out outputs/real_camel/rescore_same_model \
      --texture baked --size 512 --sigma 1e-6 --result outputs/real_camel/actionmesh.npz outputs/real_camel/stage1_arap.npz ...
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from compare_with_paper import iou  # noqa: E402
from paper_metrics import scores  # noqa: E402

from animamimic.baked import load_baked_mesh  # noqa: E402
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.render import RasterRenderer, render_in_chunks  # noqa: E402


def weights_md5(net):
    h = hashlib.md5()
    for k, v in sorted(net.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--result", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--sigma", type=float, default=1e-4)
    ap.add_argument("--texture", choices=("rig", "baked"), default="rig")
    ap.add_argument("--net", default="alex", choices=["alex", "vgg", "squeeze"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    S, device, seq = args.size, torch.device("cpu"), Path(args.seq)
    frames = sorted((seq / "frames").glob("*.png"))
    video = np.stack([np.asarray(Image.open(f).convert("RGB").resize((S, S), Image.LANCZOS))
                      for f in frames]).astype(np.float32) / 255.0
    masks = np.stack([np.asarray(Image.open(f).convert("L").resize((S, S), Image.NEAREST)) > 127
                      for f in sorted((seq / "masks").glob("*.png"))])
    if args.texture == "baked":
        mesh, src = load_baked_mesh(seq)
    else:
        mesh, src = RiggedGLB(seq / "rigged.glb").mesh(), None
    cam = Camera.from_json(seq / "camera.json", device)
    cam.image_size = S
    renderer = RasterRenderer(mesh, cam, device, sigma=args.sigma)
    net = lpips.LPIPS(net=args.net, verbose=False).eval()
    report = {"lpips_net": args.net, "lpips_version": getattr(lpips, "__version__", "?"),
              "lpips_weights_md5": weights_md5(net), "size": S, "sigma": args.sigma, "texture": args.texture,
              "scores": {}}
    print(f"LPIPS {args.net}, weights md5 {report['lpips_weights_md5']}")
    for path in ["rest"] + args.result:
        verts = (mesh.verts[None].expand(len(frames), -1, -1) if path == "rest"
                 else torch.from_numpy(np.load(path)["verts"]).float())
        if src is not None and path != "rest":
            verts = verts[:, src]
        rgb, alpha = [x.cpu() for x in render_in_chunks(renderer, verts)]
        row = {**scores(rgb.clamp(0, 1).numpy(), video, net), "mask_iou": round(iou(alpha.numpy() > 0.5, masks), 4)}
        report["scores"]["rest pose (no motion)" if path == "rest" else str(path)] = row
        print(path, row, flush=True)
    json.dump(report, open(f"{args.out}.json", "w"), indent=1, ensure_ascii=False)
    print(f"wrote {args.out}.json")


if __name__ == "__main__":
    main()

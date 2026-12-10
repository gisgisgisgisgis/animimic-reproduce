"""Frame 0 -> 3D shape with TRELLIS.2 (shape only, 512 pipeline), as an alternative to Hunyuan3D-2 in prep_09a.

Runs in the TRELLIS.2 environment on the GPU server. Loads only the shape models (no texture models, no background
remover: the input is an RGBA image whose alpha is the clip's own mask), samples the sparse structure and the 512
shape latent, decodes the mesh and writes it as an OBJ in TRELLIS's own frame (Z up, in the [-0.5, 0.5] cube).
scripts/real/trellis2_shape_to_seq.py then turns it into <seq>/shape.obj for prep_09b.

  ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers python trellis2_frame0_shape.py \
      --code <TRELLIS.2 repo> --weights <dir with TRELLIS.2-4B/, TRELLIS-image-large/, dinov3-vitl16/> \
      --image frame0_rgba.png --out shape_trellis2_raw.obj --seed 0
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", help="RGBA; the alpha channel is the object mask")
    ap.add_argument("--batch", help="JSON list of {image, seed, out}: one single-image mesh each, with the models "
                                    "loaded once (best-of-N candidates). Replaces --image/--out/--seed; existing outputs "
                                    "are skipped, and .ply outputs are written as binary")
    ap.add_argument("--extra_images", nargs="*", default=[],
                    help="more RGBA frames of the same object (e.g. every frame of the clip). With these the flow "
                         "models are conditioned on all images by multidiffusion, as TRELLIS's run_multi_image: at "
                         "each sampling step the velocity is the mean of the per-image predictions")
    ap.add_argument("--multi_mode", choices=["multidiffusion", "concat", "stochastic"], default="multidiffusion",
                    help="how --extra_images enter the flow models. multidiffusion: mean of the per-image velocities "
                         "at every step. concat: the image tokens of all frames are concatenated into one condition, so "
                         "every cross-attention layer sees all frames at once (no averaging of outputs). stochastic: "
                         "each sampling step is conditioned on one frame, cycling through them (TRELLIS's default)")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pipeline", choices=["512", "1024_cascade"], default="512",
                    help="1024_cascade (TRELLIS.2's default): shape sampled at 512, then refined at 1024")
    args = ap.parse_args()
    sys.path.insert(0, args.code)
    import numpy as np
    import torch
    from PIL import Image
    from trellis2 import models
    from trellis2.modules import image_feature_extractor
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, samplers

    W = args.weights
    cfg = json.load(open(f"{W}/TRELLIS.2-4B/pipeline.json"))["args"]
    t0 = time.time()
    pipe = Trellis2ImageTo3DPipeline({
        "sparse_structure_decoder": models.from_pretrained(f"{W}/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"),
        "sparse_structure_flow_model": models.from_pretrained(f"{W}/TRELLIS.2-4B/ckpts/ss_flow_img_dit_1_3B_64_bf16"),
        "shape_slat_flow_model_512": models.from_pretrained(f"{W}/TRELLIS.2-4B/ckpts/slat_flow_img2shape_dit_1_3B_512_bf16"),
        "shape_slat_decoder": models.from_pretrained(f"{W}/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16"),
        **({"shape_slat_flow_model_1024": models.from_pretrained(
            f"{W}/TRELLIS.2-4B/ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16")} if args.pipeline == "1024_cascade" else {}),
    })
    for k in ("sparse_structure", "shape_slat"):
        s = cfg[f"{k}_sampler"]
        setattr(pipe, f"{k}_sampler", getattr(samplers, s["name"])(**s["args"]))
        setattr(pipe, f"{k}_sampler_params", s["params"])
    pipe.shape_slat_normalization = cfg["shape_slat_normalization"]
    pipe.image_cond_model = image_feature_extractor.DinoV3FeatureExtractor(f"{W}/dinov3-vitl16")
    pipe.rembg_model = None
    pipe.low_vram = True  # each model goes to the GPU only while it runs
    pipe._device = "cpu"
    pipe.to(torch.device("cuda"))
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)

    if args.batch:
        import trimesh
        for job in json.load(open(args.batch)):
            if os.path.exists(job["out"]):
                continue
            t1 = time.time()
            image = Image.open(job["image"]).convert("RGBA")
            assert not np.all(np.asarray(image)[..., 3] == 255), f"{job['image']} needs a real alpha mask"
            image = pipe.preprocess_image(image)
            torch.manual_seed(job["seed"])
            with torch.no_grad():
                cond = pipe.get_cond([image], 512)
                coords = pipe.sample_sparse_structure(cond, 32, 1, {})
                if len(coords) == 0:  # the model gives an empty volume for some images; that candidate drops out
                    print(f"EMPTY {job['out']}: no occupied voxels (cond finite: {bool(cond['cond'].isfinite().all())})", flush=True)
                    continue
                slat = pipe.sample_shape_slat(cond, pipe.models["shape_slat_flow_model_512"], coords, {})
                mesh = pipe.decode_shape_slat(slat, 512)[0][0]
            mesh.fill_holes()
            v, f = mesh.vertices.detach().float().cpu().numpy(), mesh.faces.detach().cpu().numpy()
            tmp = job["out"] + ".tmp.ply"
            trimesh.Trimesh(v, f, process=False).export(tmp)
            os.replace(tmp, job["out"])  # the cleanup step polls for finished files
            print(f"{job['out']}: {len(v)} vertices, {time.time() - t1:.0f}s, "
                  f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        return

    images = []
    for path in [args.image, *args.extra_images]:
        image = Image.open(path).convert("RGBA")
        assert not np.all(np.asarray(image)[..., 3] == 255), f"{path} needs a real alpha mask"
        images.append(pipe.preprocess_image(image))  # crops to the alpha bbox and premultiplies; rembg is not used
    image = images[0]
    if len(images) > 1:
        base = samplers.FlowEulerSampler._inference_model
        get_cond = pipe.get_cond
        if args.multi_mode == "concat":
            def concat_cond(imgs, res):
                c = get_cond(images, res)  # cond (N, L, D) -> one sequence of N * L tokens
                return {"cond": c["cond"].reshape(1, -1, c["cond"].shape[-1]), "neg_cond": c["neg_cond"][:1]}
            pipe.get_cond = concat_cond
        else:
            step = {"k": 0}

            def multi(self, model, x_t, t, cond=None, **kwargs):
                # cond holds one row per image; the unconditional branch (neg_cond, one row) passes straight through
                if cond is None or cond.shape[0] == x_t.shape[0]:
                    return base(self, model, x_t, t, cond, **kwargs)
                if args.multi_mode == "stochastic":
                    i = step["k"] % cond.shape[0]
                    step["k"] += 1
                    return base(self, model, x_t, t, cond[i:i + 1], **kwargs)
                preds = [base(self, model, x_t, t, cond[i:i + 1], **kwargs) for i in range(cond.shape[0])]
                return sum(preds[1:], preds[0]) * (1.0 / len(preds))

            samplers.FlowEulerSampler._inference_model = multi
            pipe.get_cond = lambda imgs, res: (lambda c: {"cond": c["cond"], "neg_cond": c["neg_cond"][:1]})(
                get_cond(images, res))
        print(f"{args.multi_mode} over {len(images)} images", flush=True)
    torch.manual_seed(args.seed)
    with torch.no_grad():
        cond = pipe.get_cond([image], 512)
        coords = pipe.sample_sparse_structure(cond, 32, 1, {})
        if args.pipeline == "512":
            slat, res = pipe.sample_shape_slat(cond, pipe.models["shape_slat_flow_model_512"], coords, {}), 512
        else:
            cond_1024 = pipe.get_cond([image], 1024)
            slat, res = pipe.sample_shape_slat_cascade(
                cond, cond_1024, pipe.models["shape_slat_flow_model_512"], pipe.models["shape_slat_flow_model_1024"],
                512, 1024, coords, {}, 49152)
        print(f"shape latent at resolution {res}", flush=True)
        meshes, _ = pipe.decode_shape_slat(slat, res)
    mesh = meshes[0]
    mesh.fill_holes()
    v = mesh.vertices.detach().float().cpu().numpy()
    f = mesh.faces.detach().cpu().numpy().astype(np.int64)
    with open(args.out, "w") as fh:
        fh.writelines(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)
    print(f"wrote {args.out}: {len(v)} vertices, {len(f)} faces, bounds {v.min(0).round(3)} {v.max(0).round(3)}, "
          f"total {time.time() - t0:.0f}s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()

"""Resumable stage orchestration with independent upstream cache keys."""
import json
import subprocess
import time
import shutil
from pathlib import Path

import numpy as np

from .core import Cache, digest, file_hash, save_json
from .progress import duration


STAGES = ("prepare", "render", "video", "supervision", "joints",
          "tetrahedralize", "physics", "export")


def repo_revision(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "not-installed"


def run(config, force_stage=None, from_stage=None, until_stage=None, *, debug_images=False):
    if until_stage not in (None, "render", "video", "supervision", "joints"):
        raise ValueError("until_stage must be render, video, supervision or joints")
    if from_stage and until_stage and STAGES.index(from_stage) > STAGES.index(until_stage):
        raise ValueError("--from-stage cannot be after --until-stage")
    print("[pipeline] Loading dependencies...", flush=True)
    import torch
    from PIL import Image
    from .cli import fetch_asset
    from .glb import load_rig, rotate_rig, load_uv_material
    from .models import sample_video, segment_frames, estimate_depth
    from .trackers import track_frames, tracker_backend, tracker_repo
    from .video_backends import generate_video, backend_name
    from .optimize import tensors, fit_joints
    from .render import Renderer
    from .export import previews, write_arap_review
    from .evaluate import metrics

    device = config.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. GPU stages require an NVIDIA runtime.")
    asset = Path(config["asset_path"]) if "asset_path" in config else fetch_asset(
        config["asset"], "assets/downloads")
    cache = Cache(config.get("cache_root", ".cache/animimic"))
    asset_hash = file_hash(asset)
    run_id = digest({"config": config, "asset_sha256": asset_hash})[:12]
    run_dir = Path(config.get("output_root", "runs"))/config["asset"]/run_id
    manifest = {"config": config, "asset_sha256": asset_hash, "stages": {},
                "versions": {"torch": torch.__version__,
                             "cuda": torch.version.cuda}}
    source = Path(__file__).parent
    # Each stage includes only its own settings and ancestors, so optimizer changes
    # do not invalidate a saved reference video.
    def stage(name, settings, upstream, producer, modules):
        label = f"stage {STAGES.index(name)+1}/{len(STAGES)} {name}"
        print(f"[{label}] Checking cache...", flush=True)
        started = time.monotonic()
        produced = False
        def produce(out):
            nonlocal produced
            produced = True
            print(f"[{label}] Running", flush=True)
            return producer(out)
        key_inputs = {"settings": settings, "upstream": upstream,
                      "code": {m: file_hash(source/m) for m in modules}}
        must_exist = from_stage and STAGES.index(name) < STAGES.index(from_stage)
        key = digest({"stage": name, "inputs": key_inputs, "schema": 1})
        if must_exist and not (cache.root/name/key/"stage.json").is_file():
            raise RuntimeError(f"--from-stage requires cached predecessor {name}")
        manifest["stages"][name] = {"status": "running"}
        save_json(run_dir/"manifest.json", manifest)
        try:
            directory = cache.run(name, key_inputs, produce, name == force_stage)
        except Exception as exc:
            manifest["stages"][name] = {"status": "failed", "error": str(exc)}
            save_json(run_dir/"manifest.json", manifest)
            raise
        print(f"[{label}] {'Complete' if produced else 'Cache hit'} "
              f"| elapsed {duration(time.monotonic()-started)}", flush=True)
        record = json.loads((directory/"stage.json").read_text())
        manifest["stages"][name] = {"status": "complete", "directory": str(directory),
                                    "artifacts": record["files"]}
        save_json(run_dir/"manifest.json", manifest)
        return directory

    def prepare(out):
        data = load_rig(asset)
        if config.get("camera", {}).get("use_texture"):
            data.update(load_uv_material(asset))
        if config.get("asset_rotation"):
            data = rotate_rig(data, config["asset_rotation"])
        np.savez_compressed(out/"rig.npz", **data)
        return ["rig.npz"]
    settings = {"rotation": config["asset_rotation"]} if config.get("asset_rotation") else {}
    if config.get("camera", {}).get("use_texture"):
        settings["uv_material"] = True
    prepared = stage("prepare", settings, {"asset": asset_hash}, prepare, ["glb.py"])
    rig_path = prepared/"rig.npz"
    rig_hash = file_hash(rig_path)
    raw = dict(np.load(rig_path))
    rig = tensors(raw, device)
    camera = config.get("camera", {})
    renderer = Renderer(device, **camera)
    renderer.bind_material(rig)
    video_config = config["video"]
    backend = backend_name(video_config)

    def render(out):
        with torch.no_grad():
            image, mask = renderer(rig["vertices"], rig["faces"], rig["colors"])
        picture = Image.fromarray((image.clamp(0, 1).cpu().numpy()*255).astype(np.uint8))
        # Keep the legacy Wan image size; LTX uses the native render without a
        # redundant enlargement and resize back down.
        if backend == "wan":
            picture = picture.resize((1280, 704))
        picture.save(out/"canonical.png")
        np.save(out/"mask.npy", mask.cpu().numpy())
        return ["canonical.png", "mask.npy"]
    render_settings = camera if backend == "wan" else {**camera, "native_image": True}
    rendered = stage("render", render_settings, {"rig": rig_hash},
                     render, ["render.py"])
    shutil.copy2(rendered/"canonical.png", run_dir/"canonical.png")
    if until_stage == "render":
        print(f"[review] Input image: {run_dir/'canonical.png'}", flush=True)
        return run_dir

    def video(out):
        if config.get("reference_video"):
            shutil.copyfile(config["reference_video"], out/"reference.mp4")
        else:
            generate_video(rendered/"canonical.png", out/"reference.mp4", video_config)
        return ["reference.mp4"]
    video_inputs = {"image": file_hash(rendered/"canonical.png")}
    if backend == "wan":
        video_inputs["wan_revision"] = repo_revision(video_config.get("repo", "third_party/Wan2.2"))
    else:
        video_inputs["backend"] = backend
    if config.get("reference_video"):
        video_inputs["external_video"] = file_hash(config["reference_video"])
    generated = stage("video", video_config, video_inputs, video,
                      ["models.py", "wan_worker.py"] if backend == "wan" else ["video_backends.py"])
    reference_video = generated/"reference.mp4"
    if until_stage == "video":
        from .video_review import write_review
        write_review(rendered/"canonical.png", reference_video, run_dir, video_config)
        print(f"[review] Video: {run_dir/'reference.mp4'}", flush=True)
        print(f"[review] Contact sheet: {run_dir/'video-review.jpg'}", flush=True)
        print("[review] Stopped after video. Check the result before running later stages.", flush=True)
        return run_dir
    video_hash = file_hash(reference_video)
    settings = config.get("supervision", {})
    groups = settings.get("track_groups", {})
    tracker_name = tracker_backend(settings)
    tracker_inputs = {f"{tracker_name}_revision": repo_revision(tracker_repo(settings))}
    tracker_code = ["models.py", "render.py"]
    if tracker_name == "cowtracker":
        tracker_code.extend(["trackers.py", "cowtracker_worker.py"])
        checkpoint = settings.get("cowtracker_checkpoint")
        if checkpoint:
            tracker_inputs["cowtracker_checkpoint"] = file_hash(checkpoint)

    def supervise(out):
        frames, indices = sample_video(reference_video, out/"frames",
            video_config.get("sample_frames", 25), renderer.size[::-1])
        print(f"[supervision] SAM2 masks | {len(frames)} frames", flush=True)
        masks = segment_frames(out/"frames", np.load(rendered/"mask.npy")>.5, settings)
        with torch.no_grad():
            count = settings.get("max_tracks", 512)
            tri, beta, pixels = renderer.surface_samples(
                rig["vertices"], rig["faces"], rig["colors"], int(np.prod(renderer.size)) if groups else count)
            if groups:
                from .track_sampling import spread_samples, track_part_ids
                _, parts = track_part_ids(raw, tri.cpu().numpy(), beta.cpu().numpy(), groups)
                selected = spread_samples(pixels.cpu().numpy(), parts, count)
                ids = torch.as_tensor(selected, device=tri.device)
                tri, beta, pixels = tri[ids], beta[ids], pixels[ids]
        print(f"[supervision] {tracker_name} tracks", flush=True)
        tracks, visibility, confidence = track_frames(frames, pixels, settings)
        print("[supervision] VGGT depth", flush=True)
        depth_maps = estimate_depth(out/"frames", settings)
        xy = np.rint(tracks).astype(int)
        h, w = renderer.size
        in_bounds = (xy[..., 0]>=0)&(xy[..., 0]<w)&(xy[..., 1]>=0)&(xy[..., 1]<h)
        xy[..., 0] = xy[..., 0].clip(0, w-1)
        xy[..., 1] = xy[..., 1].clip(0, h-1)
        depth = depth_maps[np.arange(len(frames))[:, None], xy[..., 1], xy[..., 0]]
        visibility *= in_bounds
        if masks.reshape(len(masks), -1).sum(-1).min() == 0:
            raise ValueError("SAM2 lost the foreground; inspect/reject reference video")
        np.savez_compressed(out/"supervision.npz", frames=frames/255., masks=masks.astype(float),
            triangles=tri.cpu(), barycentric=beta.cpu(), tracks=tracks,
            visibility=visibility, confidence=confidence, depth=depth,
            depth_maps=depth_maps, indices=indices)
        return ["supervision.npz"]+[str(p.relative_to(out)) for p in sorted((out/"frames").glob("*.jpg"))]
    supervised = stage("supervision", settings,
        {"video": video_hash, "mask": file_hash(rendered/"mask.npy"),
         **tracker_inputs,
         "sam_revision": repo_revision("third_party/sam2"),
         "vggt_revision": repo_revision("third_party/vggt"),
         **({"rig": rig_hash} if groups else {})},
        supervise, tracker_code + (["track_sampling.py"] if groups else []))
    supervision_path = supervised/"supervision.npz"
    from .joint_review import source_fps, write_joint_review
    if debug_images or until_stage != "supervision":
        video_fps = source_fps(reference_video)
    if debug_images:
        from .supervision_review import write_review
        review = run_dir/"supervision-review"
        write_review(supervision_path, review, rig=raw, groups=groups, source_fps=video_fps)
        print(f"[review] Supervision: {review/'supervision-review.mp4'}", flush=True)
    if until_stage == "supervision":
        return run_dir
    supervision_hash = file_hash(supervision_path)
    with np.load(supervision_path) as archive:
        target_raw = {key: archive[key] for key in archive.files if key != "depth_maps"}
    target = {k: torch.as_tensor(v, device=device,
              dtype=torch.long if k in ("triangles", "indices") else torch.float32)
              for k, v in target_raw.items()}
    indices = target_raw["indices"]
    target["frame_times"] = torch.as_tensor(indices/video_fps, device=device, dtype=torch.float32)
    joint_config = config.get("joints", {})
    joint_dir = stage("joints", joint_config,
        {"rig": rig_hash, "supervision": supervision_hash,
         "fps": video_fps, "camera": camera},
        lambda out: fit_joints(rig, target, renderer, out, joint_config),
        ["rig.py", "optimize.py", "losses.py", "render.py", "evaluate.py"])
    joint_path = joint_dir/"joint_trajectory.npz"
    joint = dict(np.load(joint_path))
    arap_settings = config.get("arap")
    dt = float(np.diff(indices).mean())/video_fps

    def refine_arap(out):
        if arap_settings is None:
            return None
        from .arap import refine_surface
        print("[arap] Refining Stage 1 surface", flush=True)
        vertices = refine_surface(raw["vertices"], raw["faces"], joint["vertices"], **arap_settings)
        np.savez_compressed(out/"arap_trajectory.npz", vertices=vertices, indices=indices)
        write_arap_review(out, rig, vertices, renderer, reference_video, indices, video_fps)
        return torch.as_tensor(vertices, device=device)

    if until_stage == "joints":
        review_dir = run_dir/"joint-review"
        write_joint_review(review_dir, rig, joint["local"], renderer,
                           reference_video, indices, video_fps)
        shutil.copy2(joint_dir/"joint_diagnostics.json", review_dir/"joint_diagnostics.json")
        refine_arap(review_dir)
        print(f"[review] Joint animation: {review_dir/'joint_0.mp4'}", flush=True)
        print("[review] Stopped after joints; no tetrahedralization or FEM was run.", flush=True)
        return run_dir
    from .physics import tetrahedralize, fit_material

    joint_hash = file_hash(joint_path)
    physics_settings = config.get("physics", {})
    tet_dir = stage("tetrahedralize", physics_settings, {"rig": rig_hash},
        lambda out: tetrahedralize(raw, out, physics_settings), ["physics.py"])
    # Eq. 13 reuses the image-space objective and lambda weights from Eq. 4.
    physics_config = {**physics_settings,
                      "objective": joint_config.get("objective", "paper"),
                      "confidence_threshold": joint_config.get("confidence_threshold", .1),
                      "loss_weights": joint_config.get("loss_weights", {})}
    physics_dir = stage("physics", physics_config,
        {"tet": file_hash(tet_dir/"tetrahedral.npz"), "joint": joint_hash,
         "supervision": supervision_hash},
        lambda out: fit_material(rig, dict(np.load(tet_dir/"tetrahedral.npz")),
            torch.tensor(joint["world"], device=device), target, renderer, out,
            physics_config, dt), ["physics.py", "fem.py", "optimize.py", "losses.py"])
    def export(out):
        write_joint_review(out, rig, joint["local"], renderer,
                           reference_video, indices, video_fps)
        with np.load(physics_dir/"physics_trajectory.npz") as archive:
            physical = torch.as_tensor(archive["vertices"], device=device)
        arap = refine_arap(out)
        trajectories = {
            "initial": rig["vertices"][None].expand(len(joint["vertices"]), -1, -1),
            "joint": torch.tensor(joint["vertices"], device=device),
            "physics": physical}
        if arap is not None:
            trajectories["arap"] = arap
        report = {name: metrics(value, rig, target, renderer)
                  for name, value in trajectories.items()}
        save_json(out/"metrics.json", report)
        previews(out, rig, None, physical, renderer,
                 (target_raw["frames"]*255).astype(np.uint8), 1/dt)
        artifacts = ["joint.glb", "joint-review.json", "metrics.json"]+[p.name for p in out.glob("*.mp4")]
        return artifacts if arap is None else artifacts+["arap_trajectory.npz"]
    export_settings = {} if arap_settings is None else {"arap": arap_settings}
    stage("export", export_settings, {"joint": joint_hash,
        "physics": file_hash(physics_dir/"physics_trajectory.npz"),
        "video": video_hash, "fps": video_fps, "camera": camera,
        "supervision": supervision_hash}, export,
        ["export.py", "evaluate.py", "render.py", "joint_review.py", "rig.py"]
        + (["arap.py"] if arap_settings is not None else []))
    return run_dir

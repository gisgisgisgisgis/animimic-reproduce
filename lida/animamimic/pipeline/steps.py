"""The pipeline's steps. Each step runs in its own folder, which starts as a view of the previous step's folder (real
folders, symlinked files) and adds or replaces files: so every existing script that takes `--seq <folder>` works
unchanged, and two variants share every step up to the first one whose settings differ.

To add a step: write a function `def name(ctx) -> list` returning the commands (argv lists, `Cmd`s with extra
environment, or python callables taking ctx), decorate it with @step, and list it in a config's `steps`.
ctx.s is the step's settings from the config; ctx.args(ctx.s, ...) turns settings into `--key value` flags, so a new
script flag needs no change here. A step is left out of a chain when its settings say `skip: true` or its skip_if says so (`densify: {mode: none}`).
"""
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from animamimic.refframe import ref_frame

STEPS = {}


@dataclass
class Step:
    name: str
    fn: object
    gpu_mib: int = 0  # free GPU memory the step needs; 0 = CPU only
    replaces: tuple = ()  # files or folders of the previous view that the step rewrites
    result: str = None  # json file other variants can read values from ({ref: variant/step, key: ...})
    version: int = 1  # bump to invalidate cached outputs after changing what the step does
    skip_if: object = None  # settings -> True when the step does nothing (left out of the chain and its hash)


@dataclass
class Cmd:
    argv: list
    env: dict = field(default_factory=dict)


def step(name, **kw):
    def deco(fn):
        STEPS[name] = Step(name, fn, **kw)
        return fn
    return deco


COMMON_RESERVED = ("python", "gpu_mib", "skip", "version", "env")


class Ctx:
    def __init__(self, dir, settings, machine, input_name, code):
        self.dir, self.s, self.m, self.input, self.code = Path(dir), settings, machine, input_name, Path(code)

    def py(self, env="main"):
        return str(Path(self.m["python"][self.s.get("python", env) if env == "main" else env]).expanduser())

    def repo(self, name):
        try:
            return str(Path(self.m["repos"][name]).expanduser())
        except KeyError:
            raise SystemExit(f"machine config has no repos.{name}") from None

    def data(self, name):
        return str(Path(self.m["data"][name]).expanduser())

    def args(self, settings, skip=()):
        """{'iters': 3000, 'fit_fov': True, 'off': False, 'stage2_iters': [10, 10]} -> --iters 3000 --fit_fov
        --stage2_iters 10 10. Reserved and None values are left out."""
        out = []
        for k, v in settings.items():
            if k in skip or k in COMMON_RESERVED or v is None or v is False:
                continue
            if v is True:
                out.append(f"--{k}")
            elif isinstance(v, (list, tuple)):
                out += [f"--{k}", *map(str, v)]
            else:
                out += [f"--{k}", str(v)]
        return out


# ---- sources --------------------------------------------------------------------------------------------------------

@step("import", version=1)
def import_seq(ctx):
    """Start from an existing sequence folder (files are linked, not copied)."""
    src = Path(ctx.s["path"]).expanduser().resolve()

    def go(ctx):
        link_tree(src, ctx.dir)
    return [go]


@step("video", version=1)
def video(ctx):
    """Start from a video file (path): it becomes input_video.mp4. With a white background (as the AnimaMimic
    project-page videos), shape thresholds frame 0 for the mask, and frames.masks should be sam2."""
    src = Path(ctx.s["path"]).expanduser().resolve()

    def go(ctx):
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copyfile(src, ctx.dir / "input_video.mp4")
    return [go]


@step("davis_clip")
def davis_clip(ctx):
    """DAVIS 2017 clip -> square crop, white background, masks from the annotation (scripts/davis/prep_davis.py)."""
    return [[ctx.py(), "scripts/davis/prep_davis.py", "--davis", ctx.data("davis"), "--name", ctx.s.get("name", ctx.input),
             "--seq", str(ctx.dir), *ctx.args(ctx.s, skip=("name",))]]


# ---- mesh and camera ------------------------------------------------------------------------------------------------

ShapeSkip = ("method", "model", "multi_mode")


@step("shape", gpu_mib=16000, replaces=("shape.obj", "ref_frame.json"))
def shape(ctx):
    """One frame -> rest mesh. method: hunyuan (Hunyuan3D-2) | trellis2 | trellis2_multi (TRELLIS.2 conditioned on all
    frames, multi_mode concat or mean). ref_frame: make the mesh from this frame (index among the frames step's
    num_frames, which must match num_frames here; hunyuan only); fit, bake, masks and tracks then use it as the
    reference frame (animamimic/refframe.py)."""
    s, d = ctx.s, str(ctx.dir)
    method = s.get("method", "hunyuan")
    if s.get("ref_frame") and method != "hunyuan":
        raise SystemExit("shape.ref_frame: only method hunyuan so far")
    if method == "hunyuan":
        mask = ["--mask", f"{d}/frame0_mask.png"] if (ctx.dir / "frame0_mask.png").exists() else []
        return [[ctx.py(), "scripts/prep_09a_frame0_to_3d.py", "--video", f"{d}/input_video.mp4", *mask,
                 "--seq", d, "--repo", ctx.repo("hunyuan3d"), "--model", s.get("model") or
                 ctx.m.get("models", {}).get("hunyuan3d", "tencent/Hunyuan3D-2"), "--device", "cuda",
                 *ctx.args(s, skip=ShapeSkip)]]
    if method in ("trellis2", "trellis2_multi"):
        extra = []
        if method == "trellis2_multi":
            frames = sorted((ctx.dir / "rgba").glob("*.png"))[1:]
            extra = ["--extra_images", *map(str, frames), "--multi_mode", s.get("multi_mode", "concat")]
        env = {"ATTN_BACKEND": "xformers", "SPARSE_ATTN_BACKEND": "xformers"}
        return [
            [ctx.py(), "scripts/util/seq_tools.py", "frame0_rgba", d],
            Cmd([ctx.py("trellis2"), "scripts/remote/trellis2_frame0_shape.py", "--code", ctx.repo("trellis2"),
                 "--weights", ctx.repo("trellis2_weights"), "--image", f"{d}/frame0_rgba.png", *extra,
                 "--out", f"{d}/shape_trellis2_raw.obj",
                 *ctx.args(s, skip=ShapeSkip + ("ref_frame", "num_frames"))], env),
            [ctx.py(), "scripts/real/watertight_from_voxels.py", "--mesh", f"{d}/shape_trellis2_raw.obj",
             "--out", f"{d}/shape_trellis2_watertight.obj", "--res", "512", "--mode", "visibility"],
            [ctx.py(), "scripts/real/trellis2_shape_to_seq.py", "--raw", f"{d}/shape_trellis2_watertight.obj",
             "--seq", d, "--meshlab_python", ctx.py()],
        ]
    raise SystemExit(f"shape.method {method!r}: hunyuan, trellis2 or trellis2_multi")


@step("fit", gpu_mib=6000, replaces=("input.glb", "camera.json", "reference_mask.png"))
def fit(ctx):
    """Place the mesh so the camera sees it as in the reference frame (frame0.png: frame 0 or shape.ref_frame; fov
    fitted), and the 512 px reference mask."""
    d = str(ctx.dir)
    return [[ctx.py(), "scripts/prep_09b_fit_frame0.py", "--seq", d, "--device", "cuda", *ctx.args(ctx.s)],
            [ctx.py(), "scripts/util/seq_tools.py", "reference_mask", d]]


# ---- rig ------------------------------------------------------------------------------------------------------------

@step("unirig", gpu_mib=12000, replaces=("rigged.glb", "skeleton.fbx", "skin.fbx", "input_baked.glb", "skeleton"))
def unirig(ctx):
    d = str(ctx.dir)
    venv_bin = str(Path(ctx.py("unirig")).parent)

    def check(ctx):
        if not (ctx.dir / "rigged.glb").stat().st_size:
            raise RuntimeError("UniRig wrote no rigged.glb (its launch scripts hide errors, e.g. CUDA OOM)")
    return [Cmd(["bash", "scripts/prep_00_unirig.sh", ctx.repo("unirig"), f"{d}/input.glb", d],
                {"PATH": venv_bin + ":{PATH}"}), check]


@step("densify", gpu_mib=8000, version=3, replaces=("skin.fbx",), skip_if=lambda s: s.get("mode", "none") == "none")
def densify(ctx):
    """Add joints to UniRig's skeleton, then let UniRig predict the skin of the denser skeleton.
    mode: none | split (--cuts) | uniform (--spacing; metric euclid | geodesic | inbody, see scripts/densify_skeleton.py)."""
    s, d = ctx.s, str(ctx.dir)
    mode = s.get("mode", "none")
    if mode == "none":
        return None
    src = ctx.dir / "skeleton" / "raw_data.npz"

    rig_py = ctx.py("unirig")
    return [
        keep_source,
        [ctx.py(), "scripts/densify_skeleton.py", "--mode", mode, "--metric", s.get("metric", "euclid"),
         "--rig_glb", f"{d}/rigged.before_densify.glb", "--tet", f"{d}/tet.npz",
         "--src", f"{d}/skeleton_raw_data.before_densify.npz", "--dst", str(src),
         *ctx.args(s, skip=("mode", "metric"))],
        *unirig_skin(ctx, rig_py),
        [ctx.py(), "tools/rig_alignment_check.py", f"{d}/rigged.before_densify.glb", f"{d}/rigged.glb"],
    ]


@step("errgrow", gpu_mib=8000, version=2, replaces=("skin.fbx",))
def errgrow(ctx):
    """Grow or split bones where the last Stage 1 fit misses the video most (scripts/grow_from_error.py), then let
    UniRig predict the skin of the grown skeleton. Put a stage1 after it; repeat as errgrow@g2, stage1@g2, ...
    Settings: max_new, k_mad, abs_px, min_verts, top_frames, split_band (see the script)."""
    d = str(ctx.dir)

    def take_grown(ctx):
        shutil.copyfile(ctx.dir / "grow" / "next_raw_data.npz", ctx.dir / "skeleton" / "raw_data.npz")
    return [
        [ctx.py(), "scripts/grow_from_error.py", "--seq", d, "--src", f"{d}/skeleton/raw_data.npz",
         "--dst", f"{d}/grow/next_raw_data.npz", *ctx.args(ctx.s)],
        keep_source,
        take_grown,
        *unirig_skin(ctx, ctx.py("unirig")),
        [ctx.py(), "tools/rig_alignment_check.py", f"{d}/rigged.before_densify.glb", f"{d}/rigged.glb"],
    ]


def keep_source(ctx):
    """Keep the current rig as rigged.before_densify.glb and skeleton_raw_data.before_densify.npz (the extensions
    matter to the readers) and take the originals out of the view, so the next commands write new ones."""
    (ctx.dir / "skeleton").mkdir(exist_ok=True)
    for f, q in (("rigged.glb", "rigged.before_densify.glb"),
                 ("skeleton/raw_data.npz", "skeleton_raw_data.before_densify.npz")):
        if (ctx.dir / q).exists() or (ctx.dir / q).is_symlink():  # an earlier round's (linked, read-only)
            remove_view_entry(ctx.dir / q)
        shutil.copyfile(ctx.dir / f, ctx.dir / q)
        (ctx.dir / f).unlink()


def unirig_skin(ctx, rig_py):
    """UniRig's skin model on <dir>/skeleton/raw_data.npz, merged onto the mesh -> <dir>/rigged.glb."""
    d = str(ctx.dir)

    def clear(ctx):  # UniRig writes its skin prediction next to the skeleton; a linked (read-only) old one is in the way
        for f in (ctx.dir / "skeleton").glob("predict_skin*"):
            remove_view_entry(f)
    return [
        clear,
        Cmd([rig_py, "run.py", "--task=configs/task/quick_inference_unirig_skin.yaml", "--seed=12345",
             f"--input={d}/skeleton.fbx", f"--output={d}/skin.fbx", "--npz_dir=tmp", "--data_name=raw_data.npz"],
            {"__cwd__": ctx.repo("unirig")}),
        Cmd([rig_py, "-m", "src.inference.merge", "--require_suffix=obj,fbx,FBX,dae,glb,gltf,vrm", "--num_runs=1",
             "--id=0", f"--source={d}/skin.fbx", f"--target={d}/input_baked.glb", f"--output={d}/rigged.glb"],
            {"__cwd__": ctx.repo("unirig")}),
    ]


@step("agent_rig", gpu_mib=4000, version=2, replaces=("skin.fbx",))
def agent_rig(ctx):
    """Baseline: Claude places the skeleton by looking at renders (scripts/agent_rig.py), UniRig predicts its skin.
    Settings: model, effort, max_turns. Needs credentials for the Claude API in the environment."""
    d = str(ctx.dir)
    return [keep_source,
            [ctx.py(), "scripts/agent_rig.py", "--seq", d, "--out", f"{d}/skeleton/raw_data.npz",
             "--src_npz", f"{d}/skeleton_raw_data.before_densify.npz", *ctx.args(ctx.s)],
            *unirig_skin(ctx, ctx.py("unirig"))]


# ---- video supervision ------------------------------------------------------------------------------------------------

@step("frames", gpu_mib=2000, version=2, replaces=("frames", "masks", "reference.png"))
def frames(ctx):
    """The reference view and the video frames at the camera's size. masks: rgba (the clip's own alpha, e.g. DAVIS
    annotation) | sam2."""
    d = str(ctx.dir)
    cmds = [own("camera.json", "reference_mask.png"),  # prep_01 reads the fitted camera and writes it back
            [ctx.py(), "scripts/prep_01_render_view.py", "--seq", d, "--keep_camera"],
            [ctx.py(), "scripts/prep_02_import_video.py", "--seq", d, "--video", f"{d}/input_video.mp4",
             *ctx.args(ctx.s, skip=("masks",))]]
    if ctx.s.get("masks", "rgba") == "rgba":
        cmds.append([ctx.py(), "scripts/util/seq_tools.py", "masks_from_rgba", d])
    else:
        cmds.append([ctx.py(), "scripts/prep_04_sam2.py", "--seq", d])
    return cmds


@step("tracks", gpu_mib=12000, replaces=("tracks.npz",))
def tracks(ctx):
    """2D point tracks from the reference frame (frame 0 or shape.ref_frame). method: cowtracker | alltracker.
    CoWTracker runs in the machine's `cowtracker` python (it needs timm) and, from a later reference frame, tracks
    forward from it and time-reversed backward; AllTracker reads ref_frame.json itself."""
    method = ctx.s.get("method", "cowtracker")
    if method not in ("alltracker", "cowtracker"):
        raise SystemExit(f"tracks.method {method!r}: cowtracker or alltracker")
    if method == "alltracker":
        return [[ctx.py(), "scripts/prep_05_alltracker.py", "--seq", str(ctx.dir), "--repo", ctx.repo(method),
                 "--device", "cuda", *ctx.args(ctx.s, skip=("method",))]]
    ref = ref_frame(ctx.dir)
    return [[ctx.py("cowtracker"), "scripts/prep_05_cowtracker.py", "--seq", str(ctx.dir), "--repo", ctx.repo(method),
             *(["--ref", str(ref)] if ref else []), *ctx.args(ctx.s, skip=("method",))]]


@step("depth", gpu_mib=12000, replaces=("depth.npz",))
def depth(ctx):
    """Monocular depth per frame (VGGT)."""
    return [Cmd([ctx.py(), "scripts/prep_06_vggt.py", "--seq", str(ctx.dir), "--device", "cuda", *ctx.args(ctx.s)],
                {"PYTHONPATH": ctx.repo("vggt"), **ctx.m.get("vggt_env", {})})]


@step("tet", replaces=("tet.npz",))
def tet(ctx):
    return [[ctx.py(), "scripts/prep_07_tetmesh.py", "--seq", str(ctx.dir), *ctx.args(ctx.s)]]


@step("bake", gpu_mib=4000, replaces=("texture_baked.png", "texture_baked.npz", "textured_rest.glb",
                                      "texture_baked_check.png"))
def bake(ctx):
    return [[ctx.py(), "scripts/bake_texture.py", "--seq", str(ctx.dir), *ctx.args(ctx.s)]]


# ---- fitting --------------------------------------------------------------------------------------------------------

@step("stage1", gpu_mib=8000, replaces=("stage1.npz", "stage1.json", "stage1_vs_video.mp4"), result="stage1.json")
def stage1(ctx):
    """After an errgrow round that changed nothing (grow/<tag>.json changed: false), the fit of the same rig is reused."""
    d = str(ctx.dir)
    last = last_grow_round(ctx.dir)
    if last is not None and not last[1].get("changed", True) and not (ctx.dir / f"{last[0]}.used").exists():
        tag = last[0]

        def reuse(ctx):
            for f in ("stage1.npz", "stage1.json", "stage1_vs_video.mp4"):
                if (ctx.dir / "grow" / f"{tag}_{f}").exists():
                    shutil.copyfile(ctx.dir / "grow" / f"{tag}_{f}", ctx.dir / f)
            (ctx.dir / f"{tag}.used").touch()
            print(f"errgrow round {tag} changed nothing: reusing its fit")
        return [reuse]
    return [[ctx.py(), "scripts/run_animamimic.py", "--seq", d, "--out", d, "--device", "cuda", *ctx.args(ctx.s)]]


def last_grow_round(folder):
    """(tag, info) of the last errgrow round in a step folder (grow/g<n>.json), or None."""
    rounds = [f for f in (Path(folder) / "grow").glob("g*.json") if f.stem[1:].isdigit()]
    if not rounds:
        return None
    f = max(rounds, key=lambda f: int(f.stem[1:]))
    return f.stem, json.load(open(f))


@step("legfix", gpu_mib=8000, replaces=("stage1.npz", "stage1.json", "rigged.glb", "camera.json", "legfix"))
def legfix(ctx):
    """Not in the paper: pose the legs whose tracks cannot be trusted by searching joint angles against the mask
    (scripts/davis/limb_pose.py), then refine the rest shape with the legs fixed (refine_shape.py --limbs)."""
    d, s = str(ctx.dir), ctx.s
    refine = s.get("refine", {})

    def promote(ctx):
        """The refined rest mesh and its camera become the sequence's; the refined fit becomes stage1."""
        src = ctx.dir / "legfix"
        for f in ("rigged.glb", "camera.json"):
            replace_file(src / "seq" / f, ctx.dir / f)
        replace_file(src / "refine" / "stage1.npz", ctx.dir / "stage1.npz")
        info = json.load(open(src / "refine" / "refine.json"))
        before = json.load(open(src / "stage1.before_legfix.json"))
        json.dump({**before, "legfix": info}, open(ctx.dir / "stage1.json", "w"), indent=1)

    def keep(ctx):
        (ctx.dir / "legfix").mkdir(exist_ok=True)
        shutil.copyfile(ctx.dir / "stage1.json", ctx.dir / "legfix" / "stage1.before_legfix.json")
    return [
        keep,
        [ctx.py(), "scripts/davis/limb_pose.py", "--seq", d, "--run", d, "--animal", ctx.input,
         "--out", f"{d}/legfix/init", *ctx.args(s, skip=("refine",))],
        [ctx.py(), "scripts/davis/refine_shape.py", "--seq", d, "--run", f"{d}/legfix/init",
         "--limbs", f"{d}/legfix/init/limbs.npz", "--animal", ctx.input, "--out", f"{d}/legfix/refine",
         "--out_seq", f"{d}/legfix/seq", *ctx.args({"occluder": s.get("occluder"), **refine})],
        promote,
    ]


@step("arap", replaces=("stage1_arap.npz",))
def arap(ctx):
    d = str(ctx.dir)
    return [[ctx.py(), "scripts/arap_refine.py", "--seq", d, "--result", f"{d}/stage1.npz",
             "--out", f"{d}/stage1_arap.npz", *ctx.args(ctx.s)]]


@step("stage2", gpu_mib=8000, replaces=("fem",))
def stage2(ctx):
    d, s = str(ctx.dir), dict(ctx.s)
    crop = ctx.dir / "davis_crop.json"
    if "fps" not in s and crop.exists():  # frame rate of the loaded frames
        s["fps"] = json.load(open(crop))["fps"]
    return [[ctx.py(), "scripts/run_animamimic.py", "--seq", d, "--out", f"{d}/fem", "--stage1_from",
             f"{d}/stage1.npz", "--stage2", "--device", "cuda", *ctx.args(s)]]


@step("eval", gpu_mib=4000, version=2, replaces=("eval",), result="eval/scores.json")
def evaluate(ctx):
    """Scores of every result in the folder (Stage 1, S1+ARAP, S1+FEM): SSIM, LPIPS, mask IoU in the input view,
    surface stretch and jitter, and silhouettes from other views; plus the comparison video."""
    d = str(ctx.dir)

    def flatten(ctx):  # {method: {metric: value}} -> {"S1+ARAP/mask_iou": value, ...}
        rep = json.load(open(ctx.dir / "eval" / "compare.json"))
        flat = {f"{m}/{k}": v for m, row in rep.items() for k, v in row.items()}
        json.dump(flat, open(ctx.dir / "eval" / "scores.json", "w"), indent=1, ensure_ascii=False)
    return [lambda ctx: (ctx.dir / "eval").mkdir(exist_ok=True),
            [ctx.py(), "scripts/davis/compare.py", "--seq", d, "--run", d, "--out", f"{d}/eval/compare",
             *ctx.args(ctx.s)], flatten]


@step("nvmetrics", gpu_mib=14000, replaces=("eval/nv_vbench.json", "eval/nv_vlm.json"), result="eval/scores.json")
def nvmetrics(ctx):
    """Novel-view metrics on the views eval rendered (eval/compare_views): group 1, VBench as the paper
    (tools/nv_metrics_vbench.py, python env `vbench`); group 2, DINO similarity to the input frames and a VLM's
    normal/intact check (tools/nv_metrics_vlm.py, python env `vlm`). Settings: prompt (the motion in words, for
    VBench's overall consistency), animal (for the VLM), vlm (model id), frames, skip_vbench, skip_vlm.
    Adds "<method>/<metric>/<view>" to eval/scores.json, and the means over +-45 deg (pm45) and over the paper's
    three views (paper3)."""
    s, d = ctx.s, str(ctx.dir)
    views = f"{d}/eval/compare_views"
    cmds = []
    if not s.get("skip_vbench"):
        cmds.append([ctx.py("vbench"), "tools/nv_metrics_vbench.py", "--views", views, "--prompt",
                     s.get("prompt") or f"a {s.get('animal', 'animal')} moving", "--out", f"{d}/eval/nv_vbench.json"])
    if not s.get("skip_vlm"):
        cmds.append([ctx.py("vlm"), "tools/nv_metrics_vlm.py", "--views", views, "--animal", s.get("animal", "animal"),
                     "--out", f"{d}/eval/nv_vlm.json", *(["--vlm", s["vlm"]] if s.get("vlm") else []),
                     *(["--frames", str(s["frames"])] if s.get("frames") else [])])

    def merge(ctx):
        flat = json.load(open(ctx.dir / "eval" / "scores.json"))
        for f in ("nv_vbench.json", "nv_vlm.json"):
            p = ctx.dir / "eval" / f
            if not p.exists():
                continue
            for m, per_view in json.load(open(p))["scores"].items():
                metrics = {k for row in per_view.values() for k, v in row.items() if isinstance(v, (int, float))}
                for k in metrics:
                    vals = {v: row[k] for v, row in per_view.items() if k in row}
                    for v, x in vals.items():
                        flat[f"{m}/{k}/{v}"] = x
                    for tag, group in (("pm45", ("p45", "m45")), ("paper3", ("input", "p45", "m45"))):
                        if all(g in vals for g in group):
                            flat[f"{m}/{k}/{tag}"] = round(sum(vals[g] for g in group) / len(group), 4)
        replace_scores = ctx.dir / "eval" / "scores.json"
        remove_view_entry(replace_scores)
        json.dump(flat, open(replace_scores, "w"), indent=1, ensure_ascii=False)
    return [*cmds, merge]


# ---- helpers --------------------------------------------------------------------------------------------------------

def link_tree(src, dst):
    """dst mirrors src: real folders, every file a symlink to the real file behind src's entry."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name.startswith("."):  # .step.json, .log, .failed of the previous step
            continue
        q = dst / p.name
        if p.is_dir():
            link_tree(p, q)
        elif not q.exists():
            q.symlink_to(p.resolve())


def remove_view_entry(path):
    """Remove a file or folder of the view without touching what its links point to."""
    path = Path(path)
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def own(*names):
    """A command that turns linked files of the view into the step's own copies, for commands that read a file and
    write it back (the linked originals are read-only)."""
    def go(ctx):
        for n in names:
            p = ctx.dir / n
            if p.is_symlink():
                replace_file(p.resolve(), p)
    go.__name__ = "own " + " ".join(names)
    return go


def replace_file(src, dst):
    remove_view_entry(dst)
    shutil.copyfile(src, dst)

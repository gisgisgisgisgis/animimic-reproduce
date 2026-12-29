"""Novel-view metrics, group 1: VBench on every rendered view, as AnimaMimic's Table 1 (aesthetic quality VBAQ,
overall consistency VBOC, imaging quality VBIQ; the paper renders the input view and +-45 deg), plus subject
consistency. Run in the `vbench` env (pip install vbench; it pins transformers 4.33):

  python tools/nv_metrics_vbench.py --views <run>/eval/compare_views --prompt "a puppy opens its mouth ..." \
      --out <run>/eval/nv_vbench.json

--views is the folder scripts/davis/compare.py writes. The input video is scored too, as a reference point.
overall_consistency is the ViCLIP similarity between the video and --prompt (the motion described in words; the
paper does not give its prompts). VBench downloads its models to $VBENCH_CACHE_DIR (default ~/.cache/vbench).
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

DIMENSIONS = ["aesthetic_quality", "imaging_quality", "overall_consistency", "subject_consistency"]
SHORT = {"aesthetic_quality": "vb_aesthetic", "imaging_quality": "vb_imaging",
         "overall_consistency": "vb_overall", "subject_consistency": "vb_subject"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dimensions", nargs="*", default=DIMENSIONS)
    args = ap.parse_args()

    import torch
    from vbench import VBench

    vdir = Path(args.views).resolve()
    info = json.load(open(vdir / "views.json"))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        videos = tmp / "videos"
        videos.mkdir()
        names = {"input": ("input", "input")}
        (videos / "input.mp4").symlink_to(vdir / "input.mp4")
        for m, d in info["methods"].items():
            for v in info["views"]:
                key = f"{d}__{v}"
                names[key] = (m, v)
                (videos / f"{key}.mp4").symlink_to(vdir / d / f"{v}.mp4")
        prompts = {f"{k}.mp4": args.prompt for k in names}
        # full_info_dir is only read in the standard mode; custom input builds its own
        vb = VBench(torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                    os.path.join(os.path.dirname(__import__("vbench").__file__), "VBench_full_info.json"), str(tmp))
        vb.evaluate(videos_path=str(videos), name="nv", prompt_list=prompts, dimension_list=args.dimensions,
                    mode="custom_input")
        raw = json.load(open(tmp / "nv_eval_results.json"))

    report = {}
    for dim, (_, per_video) in raw.items():
        for r in per_video:
            m, v = names[Path(r["video_path"]).stem]
            x = float(r["video_results"]) / (100.0 if dim == "imaging_quality" else 1.0)  # MUSIQ is 0-100; the paper reports 0-1
            report.setdefault(m, {}).setdefault(v, {})[SHORT.get(dim, dim)] = round(x, 4)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    json.dump({"meta": {"prompt": args.prompt, "dimensions": args.dimensions}, "scores": report},
              open(args.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

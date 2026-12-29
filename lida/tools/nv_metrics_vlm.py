"""Novel-view metrics, group 2: how much each rendered view still looks like the animal in the input video (DINO),
and whether a vision-language model finds the animal normal and intact in it (the check of tools/frame_qa_vlm.py,
here with transformers on CUDA). Run in the `vlm` env (transformers >= 4.57):

  python tools/nv_metrics_vlm.py --views <run>/eval/compare_views --animal dog --out <run>/eval/nv_vlm.json

--views is the folder scripts/davis/compare.py writes (views.json, input.mp4, <method>/<view>.mp4).

DINO: DINOv2 (facebook/dinov2-base) CLS features of every rendered frame and of the input frame at the same time,
each cropped to the animal (non-white pixels) and padded square; the score is their cosine similarity, averaged over
frames. In the input view it measures the fit; in the other views it asks whether the animal is still recognizably
the same from there (no truth exists for those views, so the input frame is the reference).

VLM: Qwen3-VL (default 4B Instruct, bf16, ~10 GB) looks at --frames evenly spaced frames of every view and answers
with a score 1-10 and normal yes/no, greedy. Reported per view: mean score, fraction judged normal, and the problems
it named.
"""
import argparse
import json
import re
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image

PROMPT = (
    "This image is one frame of a 3D animation of a {animal}, rendered on a white background. "
    "Judge only whether the {animal} itself looks normal and intact. Look carefully for: torn, stretched or "
    "pinched surfaces; holes or cracks; parts sticking out; missing, extra, twisted or broken legs, ears or tail; "
    "legs passing through each other; melted or blobby shapes; smeared or streaked texture; wrong colors. "
    'Reply with JSON only, no other text: {{"score": <integer 1-10, 10 = a normal, intact {animal}>, '
    '"normal": "yes" or "no", "problem": "<the most visible problem in a few words, or none>"}}'
)


def crop_square(frame, pad=0.08, thresh=245):
    """The animal on white, cropped to its box and padded to a square (white)."""
    fg = (frame < thresh).any(-1)
    if not fg.any():
        return Image.fromarray(frame)
    ys, xs = np.nonzero(fg)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(max(y1 - y0, x1 - x0) * (1 + 2 * pad))
    out = np.full((side, side, 3), 255, np.uint8)
    oy, ox = (side - (y1 - y0)) // 2, (side - (x1 - x0)) // 2
    out[oy:oy + y1 - y0, ox:ox + x1 - x0] = frame[y0:y1, x0:x1]
    return Image.fromarray(out)


@torch.no_grad()
def dino_features(model, proc, frames, device, batch=32):
    feats = []
    for i in range(0, len(frames), batch):
        x = proc(images=[crop_square(f) for f in frames[i:i + batch]], return_tensors="pt").to(device)
        f = model(**x).pooler_output
        feats.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
    return torch.cat(feats)


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return {"score": int(d.get("score", 0)), "normal": str(d.get("normal", "")).lower().startswith("y"),
                    "problem": str(d.get("problem", ""))}
        except (ValueError, TypeError):
            pass
    s = re.search(r'"score"\s*:\s*(\d+)', text)
    return {"score": int(s.group(1)) if s else 0, "normal": '"yes"' in text, "problem": text.strip()[:80]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True)
    ap.add_argument("--animal", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vlm", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--dino", default="facebook/dinov2-base")
    ap.add_argument("--frames", type=int, default=8, help="frames per view shown to the VLM")
    ap.add_argument("--no_vlm", action="store_true")
    args = ap.parse_args()

    from transformers import AutoImageProcessor, AutoModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vdir = Path(args.views)
    info = json.load(open(vdir / "views.json"))
    video = iio.imread(vdir / "input.mp4")
    renders = {(m, v): iio.imread(vdir / d / f"{v}.mp4") for m, d in info["methods"].items() for v in info["views"]}

    dm, dp = AutoModel.from_pretrained(args.dino).to(device).eval(), AutoImageProcessor.from_pretrained(args.dino)
    ref = dino_features(dm, dp, video, device)
    report = {m: {} for m in info["methods"]}
    for (m, v), frames in renders.items():
        f = dino_features(dm, dp, frames, device)
        n = min(len(f), len(ref))
        report[m][v] = {"dino": round(float((f[:n] * ref[:n]).sum(-1).mean()), 4)}
        print(m, v, report[m][v], flush=True)
    del dm

    if not args.no_vlm:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        model = AutoModelForImageTextToText.from_pretrained(args.vlm, torch_dtype=torch.bfloat16).to(device).eval()
        proc = AutoProcessor.from_pretrained(args.vlm)
        prompt = PROMPT.format(animal=args.animal)
        for (m, v), frames in renders.items():
            idx = np.linspace(0, len(frames) - 1, min(args.frames, len(frames))).round().astype(int)
            answers = []
            for i in idx:
                msgs = [{"role": "user", "content": [{"type": "image", "image": crop_square(frames[i])},
                                                     {"type": "text", "text": prompt}]}]
                x = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                             return_tensors="pt").to(device)
                with torch.no_grad():
                    out = model.generate(**x, max_new_tokens=80, do_sample=False)
                text = proc.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
                answers.append({"frame": int(i), **parse(text)})
            report[m][v].update({
                "vlm_score": round(float(np.mean([a["score"] for a in answers])), 3),
                "vlm_normal": round(float(np.mean([a["normal"] for a in answers])), 3),
                "vlm_answers": answers})
            print(m, v, {k: report[m][v][k] for k in ("vlm_score", "vlm_normal")}, flush=True)

    meta = {"dino": args.dino, "vlm": None if args.no_vlm else args.vlm, "frames": args.frames,
            "prompt": PROMPT.format(animal=args.animal)}
    json.dump({"meta": meta, "scores": report}, open(args.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

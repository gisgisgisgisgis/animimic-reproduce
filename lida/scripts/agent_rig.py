"""Baseline: Claude places the rig. An agent looks at the video's first frame and renders of the rest mesh, places
joints with a parent hierarchy, renders the mesh with its skeleton drawn on from any angle, fixes what looks wrong,
and finishes. The skeleton is written as UniRig's skeleton npz, so UniRig's skin model predicts the weights exactly as
for densify_skeleton.py (pipeline step `agent_rig`).

  python scripts/agent_rig.py --seq <seq> --out <seq>/skeleton/raw_data.npz [--model claude-opus-5-6] [--max_turns 40]

Needs the `anthropic` package and credentials (ant auth login, or ANTHROPIC_API_KEY). The whole conversation, every
rendered image and the final skeleton are saved next to --out (agent_rig.json, agent_rig_views/), so a run can be
inspected and its cost read from the usage totals.

Coordinates the agent sees and writes are those of the normalized rest mesh (centered, longest side 1), the same frame
as Stage 1; they are mapped into UniRig's npz frame with the affine map fitted on UniRig's own joints.
"""
import argparse
import base64
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402
from animamimic.render import RasterRenderer  # noqa: E402

SYSTEM = """You are rigging a 3D animal mesh so that it can be animated to follow a video of that animal. You place the \
skeleton: joints (3D points inside the body) and a parent for each joint, as a tree with one root. A skin model will \
later decide which joints move which part of the surface, and an optimizer will rotate every joint to match the video, \
so the skeleton must let every part that moves in the video move on its own: spine, neck, head, jaw if the mouth \
opens, tail, and every leg with its upper leg, lower leg and foot. Joints sit where the body bends (hips, shoulders, \
knees, ankles, along the spine and neck), inside the volume, roughly on the midline of each limb. Each leg's chain hangs \
from the spine (hip or shoulder), never from another leg. Joints that no part of the body needs only make the fit \
harder; parts that move with no joint of their own cannot follow the video.

Work in the mesh's coordinates: the mesh is centered at the origin and its longest side is 1. Every render tells you \
which world direction points right, up and toward the viewer in that image. Use render_views to look at the mesh from \
the angles you need, set_skeleton to place or replace the whole skeleton (you see warnings, e.g. joints outside the \
body), render again with the skeleton drawn on to check it from several sides (legs from the front and from below; \
left and right legs must not swap), fix it, and call finish when the skeleton is right."""

TOOLS = [
    {"name": "render_views", "strict": True,
     "description": "Render the rest mesh (textured from the video's first frame) from up to 4 views. Each view is "
                    "azimuth and elevation in degrees around the mesh center; azimuth 0, elevation 0 looks along -z. "
                    "With show_skeleton the current skeleton is drawn on: bones as lines, joints as dots with their "
                    "index (filled = in the half of the body nearer the viewer, hollow = in the far half). Returns the images and, for each, the world "
                    "directions of image right, image up and toward the viewer.",
     "input_schema": {"type": "object", "additionalProperties": False, "required": ["views", "show_skeleton"],
                      "properties": {
                          "views": {"type": "array", "items": {
                              "type": "object", "additionalProperties": False, "required": ["azimuth", "elevation"],
                              "properties": {"azimuth": {"type": "number"}, "elevation": {"type": "number"}}}},
                          "show_skeleton": {"type": "boolean"}}}},
    {"name": "set_skeleton", "strict": True,
     "description": "Replace the whole skeleton. Joints are listed parents first; parent is the index of an earlier "
                    "joint in this list, or -1 for the single root. Positions are in mesh coordinates. Returns the "
                    "joint count and warnings (joint outside the body, very short bones, a leg hanging from a leg).",
     "input_schema": {"type": "object", "additionalProperties": False, "required": ["joints"],
                      "properties": {"joints": {"type": "array", "items": {
                          "type": "object", "additionalProperties": False,
                          "required": ["name", "parent", "x", "y", "z"],
                          "properties": {"name": {"type": "string"}, "parent": {"type": "integer"},
                                         "x": {"type": "number"}, "y": {"type": "number"},
                                         "z": {"type": "number"}}}}}}},
    {"name": "finish", "strict": True,
     "description": "End: the current skeleton is final. Give a short note on what you placed and why.",
     "input_schema": {"type": "object", "additionalProperties": False, "required": ["note"],
                      "properties": {"note": {"type": "string"}}}},
]


def png_block(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(buf.getvalue()).decode()}}


def axis_text(cam):
    """World directions of image right, image up and toward the viewer."""
    R = cam.R.cpu().numpy()  # columns: view axes in world; pixel x grows with -view x, pixel y with -view y
    right, up, toward = -R[:, 0], R[:, 1], -R[:, 2]
    f = lambda v: "(" + ", ".join(f"{c:+.2f}" for c in v) + ")"  # noqa: E731
    return f"image right = {f(right)}, image up = {f(up)}, toward viewer = {f(toward)}"


class Scene:
    def __init__(self, seq, device, size=448):
        self.seq, self.device, self.size = Path(seq), device, size
        glb = RiggedGLB(self.seq / "rigged.glb")
        self.glb, self.mesh = glb, glb.mesh()
        self.V = self.mesh.verts.numpy().astype(np.float64)
        tet = np.load(self.seq / "tet.npz")
        self.tv, self.tets = tet["verts"], tet["tets"]  # tet.npz is in the normalized frame (prep_07_tetmesh.py)
        from scipy.spatial import cKDTree
        self.tree = cKDTree(self.tv[self.tets].mean(1))
        self.skel = None

    def inside(self, p, k=48):
        """Is p inside one of the k tets whose centroids are nearest (barycentric test)."""
        for t in self.tree.query(p, k=k)[1]:
            a, b, c, d = self.tv[self.tets[t]]
            M = np.stack([b - a, c - a, d - a], 1)
            try:
                w = np.linalg.solve(M, p - a)
            except np.linalg.LinAlgError:
                continue
            if w.min() >= -1e-6 and w.sum() <= 1 + 1e-6:
                return True
        return False

    def camera(self, azim, elev):
        return Camera.look_at(2.4, float(elev), float(azim), 35.0, self.size, device=self.device)

    def render(self, cam, skeleton=True):
        r = RasterRenderer(self.mesh, cam, self.device, sigma=1e-6)
        with torch.no_grad():
            rgb, alpha = r(self.mesh.verts.to(self.device)[None])
            near, far = self._depth(cam)
        img = Image.fromarray((rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        if skeleton and self.skel:
            draw = ImageDraw.Draw(img)
            J = torch.tensor([[j["x"], j["y"], j["z"]] for j in self.skel], dtype=torch.float32, device=self.device)
            xy, zz = cam.project(J)
            xy, zz = xy.cpu().numpy(), zz.cpu().numpy()
            for i, j in enumerate(self.skel):
                if j["parent"] >= 0:
                    draw.line([tuple(xy[j["parent"]]), tuple(xy[i])], fill=(230, 30, 30), width=2)
            for i in range(len(self.skel)):
                x, y = xy[i]
                xi, yi = int(round(x)), int(round(y))
                far_half = 0 <= xi < self.size and 0 <= yi < self.size and np.isfinite(near[yi, xi]) \
                    and zz[i] > 0.5 * (near[yi, xi] + far[yi, xi])
                draw.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(20, 20, 200), width=2,
                             fill=None if far_half else (20, 20, 200))
                draw.text((x + 5, y - 6), str(i), fill=(0, 0, 0))
        return img

    def _depth(self, cam):
        """Nearest and farthest surface depth per pixel, by splatting the vertices."""
        xy, z = cam.project(self.mesh.verts.to(self.device))
        xy, z = xy.cpu().numpy(), z.cpu().numpy()
        near, far = np.full((self.size, self.size), np.inf), np.full((self.size, self.size), -np.inf)
        ix, iy = np.clip(np.round(xy).astype(int), 0, self.size - 1).T
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                at = (np.clip(iy + dy, 0, self.size - 1), np.clip(ix + dx, 0, self.size - 1))
                np.minimum.at(near, at, z)
                np.maximum.at(far, at, z)
        return near, far

    # ---- tools --------------------------------------------------------------------------------------------------
    def render_views(self, views, show_skeleton):
        if not 1 <= len(views) <= 4:
            return [{"type": "text", "text": "Error: give 1 to 4 views."}], []
        out, imgs = [], []
        for v in views:
            cam = self.camera(v["azimuth"], v["elevation"])
            img = self.render(cam, show_skeleton)
            imgs.append(img)
            out.append({"type": "text", "text": f"azimuth {v['azimuth']:g}, elevation {v['elevation']:g}: "
                                                f"{axis_text(cam)}"})
            out.append(png_block(img))
        return out, imgs

    def set_skeleton(self, joints):
        warn = []
        if not joints:
            return "Error: no joints."
        roots = [i for i, j in enumerate(joints) if j["parent"] < 0]
        if len(roots) != 1:
            return f"Error: need exactly one root (parent -1), got {len(roots)}."
        for i, j in enumerate(joints):
            if j["parent"] >= i:
                return f"Error: joint {i} ({j['name']}) has parent {j['parent']}; parents must come earlier."
        P = np.array([[j["x"], j["y"], j["z"]] for j in joints])
        for i, j in enumerate(joints):
            if not self.inside(P[i]):
                warn.append(f"joint {i} ({j['name']}) is outside the body")
            if j["parent"] >= 0 and np.linalg.norm(P[i] - P[j["parent"]]) < 0.01:
                warn.append(f"bone {j['parent']}->{i} is shorter than 0.01")
        self.skel = joints
        return f"{len(joints)} joints set." + (" Warnings: " + "; ".join(warn) if warn else " No warnings.")


def write_unirig_npz(scene, src_npz, dst):
    """The agent's skeleton in UniRig's skeleton npz, in UniRig's frame (affine map fitted on UniRig's joints)."""
    from densify_skeleton import load_source_rig
    d = dict(np.load(src_npz, allow_pickle=True))
    M, scale, *_ = load_source_rig(scene.seq / "rigged.glb", d)
    skel = scene.skel
    P = np.array([[j["x"], j["y"], j["z"]] for j in skel], np.float64)
    J = np.c_[P, np.ones(len(P))] @ M  # M maps the normalized frame to UniRig's
    kids = {i: [k for k, j in enumerate(skel) if j["parent"] == i] for i in range(len(skel))}
    tails = []
    for i in range(len(skel)):
        if kids[i]:
            tails.append(J[kids[i]].mean(0))
        else:  # leaf: continue the parent bone's direction a little
            p = skel[i]["parent"]
            dirn = J[i] - J[p] if p >= 0 else np.array([0, 0.05 * scale, 0])
            tails.append(J[i] + 0.3 * dirn)
    parents = np.empty(len(skel), dtype=object)
    parents[:] = [None if j["parent"] < 0 else j["parent"] for j in skel]
    names = [f"agent_{i}_{j['name']}"[:60] for i, j in enumerate(skel)]
    mats = np.tile(np.eye(4, dtype=np.float32), (len(skel), 1, 1))
    mats[:, :3, 3] = J
    d.update(joints=J.astype(np.float32), tails=np.asarray(tails, np.float32), parents=parents,
             names=np.asarray(names), matrix_local=mats, skin=np.zeros((d["skin"].shape[0], len(skel)), np.float32))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True, help="skeleton npz to write (UniRig format)")
    ap.add_argument("--src_npz", default=None, help="UniRig's skeleton npz of this mesh (default <seq>/skeleton/raw_data.npz)")
    ap.add_argument("--model", default="claude-opus-5-6")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max_turns", type=int, default=40)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    import anthropic

    scene = Scene(args.seq, torch.device(args.device))
    out = Path(args.out)
    log_dir = out.parent / "agent_rig_views"
    log_dir.mkdir(parents=True, exist_ok=True)
    src_cam = Camera.from_json(scene.seq / "camera.json", scene.device)
    src_cam.image_size = scene.size
    frame0 = Image.open(scene.seq / "frame0.png").convert("RGB").resize((scene.size, scene.size))
    first = [
        {"type": "text", "text": "The first frame of the video:"}, png_block(frame0),
        {"type": "text", "text": f"The rest mesh from the video's camera ({axis_text(src_cam)}):"},
        png_block(scene.render(src_cam, skeleton=False)),
    ]
    first_views, _ = scene.render_views([{"azimuth": a, "elevation": 15} for a in (0, 90, 180, 270)], False)
    content = first + [{"type": "text", "text": "Four views around the mesh:"}] + first_views + [
        {"type": "text", "text": "Place the skeleton for this animal, check it from several sides, and finish."}]
    messages = [{"role": "user", "content": content}]

    client = anthropic.Anthropic()
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
    transcript, note, n_img = [], None, 0
    for turn in range(args.max_turns):
        resp = client.beta.messages.create(
            model=args.model, max_tokens=16000, system=SYSTEM, tools=TOOLS, messages=messages,
            thinking={"type": "adaptive"}, output_config={"effort": args.effort},
            cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        for k in usage:
            usage[k] += getattr(resp.usage, k, 0) or 0
        texts = [b.text for b in resp.content if b.type == "text"]
        calls = [b for b in resp.content if b.type == "tool_use"]
        transcript.append({"turn": turn, "model": resp.model, "stop": resp.stop_reason, "text": texts,
                           "calls": [{"name": c.name, "input": c.input} for c in calls]})
        print(f"turn {turn}: {resp.stop_reason}, {[c.name for c in calls]}", flush=True)
        if resp.stop_reason == "schema_enforcement_failed":  # discard, run none of its calls, ask again
            continue
        if resp.stop_reason != "tool_use":
            if resp.stop_reason == "end_turn" and scene.skel:
                messages += [{"role": "assistant", "content": resp.content},
                             {"role": "user", "content": "Call finish when the skeleton is final."}]
                continue
            raise SystemExit(f"stopped: {resp.stop_reason} ({resp.stop_details if hasattr(resp, 'stop_details') else ''})")
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for c in calls:
            try:
                if c.name == "render_views":
                    blocks, imgs = scene.render_views(c.input["views"], c.input["show_skeleton"])
                    for img in imgs:
                        img.save(log_dir / f"{n_img:03d}.png")
                        n_img += 1
                    results.append({"type": "tool_result", "tool_use_id": c.id, "content": blocks})
                elif c.name == "set_skeleton":
                    results.append({"type": "tool_result", "tool_use_id": c.id,
                                    "content": scene.set_skeleton(c.input["joints"])})
                elif c.name == "finish":
                    if not scene.skel:
                        results.append({"type": "tool_result", "tool_use_id": c.id, "is_error": True,
                                        "content": "No skeleton set yet."})
                    else:
                        note = c.input["note"]
                        results.append({"type": "tool_result", "tool_use_id": c.id, "content": "Done."})
                else:
                    results.append({"type": "tool_result", "tool_use_id": c.id, "is_error": True,
                                    "content": f"unknown tool {c.name}"})
            except (KeyError, TypeError, ValueError) as e:
                results.append({"type": "tool_result", "tool_use_id": c.id, "is_error": True, "content": f"Error: {e}"})
        messages.append({"role": "user", "content": results})
        if note is not None:
            break
    else:
        print(f"[warn] no finish after {args.max_turns} turns; using the last skeleton")
    if not scene.skel:
        raise SystemExit("the agent set no skeleton")

    write_unirig_npz(scene, args.src_npz or scene.seq / "skeleton" / "raw_data.npz", out)
    json.dump({"model": args.model, "effort": args.effort, "turns": len(transcript), "usage": usage, "note": note,
               "skeleton": scene.skel, "transcript": transcript, "time": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(out.parent / "agent_rig.json", "w"), indent=1, ensure_ascii=False)
    print(f"{len(scene.skel)} joints after {len(transcript)} turns; usage {usage}; wrote {out}")


if __name__ == "__main__":
    main()

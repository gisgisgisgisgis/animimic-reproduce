"""Look at rigged models in the browser: the mesh in 3D (drag to orbit), its skeleton, skin weights as colors,
and the Stage 1 motion if there is one. Joints that a rig controller cut (froze) are drawn grey.

  # a page that opens anywhere (models embedded; needs internet only for three.js)
  python scripts/viewer.py export out.html MODEL [MODEL ...]
  # or serve a folder of runs and pick models from a list
  python scripts/viewer.py serve MODEL [MODEL ...] --port 8000

MODEL is a .glb file or a folder with rigged.glb, e.g. a step folder (<work>/steps/stage1-...) or a variant link
(<work>/exp/camel_rig/camel/growcut_all). In a folder:
  - stage1.npz (from run_animamimic.py) adds the fitted motion as a glTF animation (unless --no_motion)
    and its `frozen` mask marks the cut joints;
  - stage1.json adds the joint count and the fit's summary line.
Name a model with NAME=PATH; otherwise the folder's name is used.

The motion needs the pipeline's python (torch); viewing a plain .glb needs only numpy and pygltflib.
"""
import argparse
import base64
import http.server
import json
import os
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "tools" / "viewer" / "viewer.html"
sys.path.insert(0, str(ROOT))


def joint_names(glb_path):
    """Joint names in the order Stage 1 uses (RiggedGLB puts parents before children)."""
    from animamimic.gltf_rig import RiggedGLB
    g = RiggedGLB(glb_path)
    return [g.g.nodes[n].name or f"joint{j}" for j, n in enumerate(g.joint_nodes)]


def fps_of(folder):
    for f in ("davis_crop.json", "frames/meta.json"):
        p = folder / f
        if p.exists():
            fps = json.load(open(p)).get("fps")
            if fps:
                return float(fps)
    return None


def prepare(spec, motion=True, fps=None, cache=None, seq=None):
    """One model: {name, glb path, meta}. `seq`: the folder with rigged.glb when it is not the run folder itself
    (runs made outside the runner keep stage1.npz and the rig apart)."""
    name, _, path = spec.rpartition("=") if "=" in spec else ("", "", spec)
    p = Path(path).expanduser()
    if p.is_dir():
        folder = p
        seq = Path(seq).expanduser() if seq else p
        glb = seq / "rigged.glb"
        if not glb.exists():
            raise SystemExit(f"{seq}: no rigged.glb")
    else:
        folder, glb = p.parent, p
    name = name or (p.name if p.is_dir() else p.stem)
    meta = {}
    npz, js = folder / "stage1.npz", folder / "stage1.json"
    if js.exists():
        j = json.load(open(js))
        parts = []
        if "joints_left" in j:
            parts.append(f"Stage 1 留下 {j['joints_left']} 個關節")
        if j.get("merge_by"):
            parts.append(f"切法 {j['merge_by']}")
        meta["info"] = "，".join(parts)
    try:  # bones with no child joint end at a tail the glb does not store: from UniRig's npz, in the glb's mesh space
        sys.path.insert(0, str(ROOT / "scripts"))
        from view_rig import leaf_tails
        from animamimic.gltf_rig import RiggedGLB
        g = RiggedGLB(glb)
        rig = g.rig()
        tails = leaf_tails(glb.parent, rig)
        if tails:
            meta["tails"] = {rig.names[j]: (t.numpy().astype(float) / g.scale + g.center).round(6).tolist()
                             for j, t in tails.items()}
    except Exception as e:  # noqa: BLE001  (the tails are a drawing aid; the model loads without them)
        print(f"{name}: no bone tails ({e})")
    if npz.exists() and p.is_dir():
        import numpy as np
        d = np.load(npz)
        if "frozen" in d:
            names = joint_names(glb)
            meta["frozen"] = [n for n, f in zip(names, d["frozen"]) if f]
        if motion and "r6d" in d:
            T = d["r6d"].shape[0]
            rate = fps or fps_of(folder) or fps_of(seq) or 10.0
            meta["frames"] = int(T)
            out = Path(cache) / f"{name}.glb"
            subprocess.run([sys.executable, str(ROOT / "scripts" / "export_animated_glb.py"), "--seq", str(seq),
                            "--stage1", str(npz), "--duration", str((T - 1) / rate), "--out", str(out)],
                           check=True, stdout=subprocess.DEVNULL)
            glb = out
    return {"name": name, "glb_path": str(glb), "meta": meta}


def export(models, out):
    page = VIEWER.read_text()
    data = {"models": [{"name": m["name"], "meta": m["meta"],
                        "glb": base64.b64encode(Path(m["glb_path"]).read_bytes()).decode()} for m in models]}
    tag = '<script id="embedded" type="application/json">null</script>'
    assert tag in page
    page = page.replace(tag, '<script id="embedded" type="application/json">'
                        + json.dumps(data).replace("</", "<\\/") + "</script>")
    Path(out).write_text(page)
    print(f"wrote {out} ({Path(out).stat().st_size / 1e6:.1f} MB, {len(models)} models)")


def serve(models, port, host):
    files = {f"/m/{i}.glb": m["glb_path"] for i, m in enumerate(models)}
    index = json.dumps([{"name": m["name"], "url": f"m/{i}.glb", "meta": m["meta"]} for i, m in enumerate(models)])

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                body, kind = VIEWER.read_bytes(), "text/html; charset=utf-8"
            elif path == "/index.json":
                body, kind = index.encode(), "application/json"
            elif path in files:
                body, kind = Path(files[path]).read_bytes(), "model/gltf-binary"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer((host, port), Handler)
    print(f"open http://{'localhost' if host in ('', '0.0.0.0', '127.0.0.1') else host}:{port}/  ({len(models)} models; "
          "on a server, forward the port: ssh -L {port}:localhost:{port} ...)".replace("{port}", str(port)))
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["export", "serve"])
    ap.add_argument("args", nargs="+", help="export: OUT.html MODEL...; serve: MODEL...")
    ap.add_argument("--no_motion", action="store_true", help="do not add the Stage 1 motion")
    ap.add_argument("--fps", type=float, help="frame rate of the fitted frames (default: from the folder, else 10)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    specs = a.args[1:] if a.cmd == "export" else a.args
    if not specs:
        ap.error("give at least one model")
    with tempfile.TemporaryDirectory() as tmp:
        models = [prepare(s, motion=not a.no_motion, fps=a.fps, cache=tmp) for s in specs]
        names = [m["name"] for m in models]
        if len(set(names)) < len(names):
            raise SystemExit(f"two models share a name: {names}; name them with NAME=PATH")
        if a.cmd == "export":
            export(models, a.args[0])
        else:
            serve(models, a.port, a.host)


if __name__ == "__main__":
    main()

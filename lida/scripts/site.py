"""Results website: a home page listing every comparison, and per comparison a page with the runs' videos side by side
(synced, input view and novel views), their numbers (table + bars + Stage 1 loss curves) and a 3D page with each
run's rigged mesh (drag to orbit, skeleton, skin weights, Stage 1 motion, cut joints in grey).

  # one page per input of an experiment (runs from scripts/run.py)
  python scripts/site.py build SITE configs/exp/paper_dog.yaml -m gpu9
  # runs made by hand: a small YAML listing them (see configs/site/camel_ae.yaml)
  python scripts/site.py build SITE configs/site/camel_ae.yaml
  # look at it (3D needs http; on a server forward the port: ssh -L 8000:localhost:8000 ...)
  python scripts/site.py serve SITE --port 8000

Build adds or replaces the named pages and keeps the others, so the site grows one experiment at a time.
Run it with the pipeline's python (torch, to write the motion into the glb); --no_3d skips the 3D pages.

An experiment config may say how its page reads:
  site:
    title: Dog — UniRig vs rigs grown and cut by the video loss
    note: what the page compares, in a sentence or two
    labels: {unirig: UniRig as it is (before)}      # shown instead of the variant name
A hand-made list (no `steps`; one page per file):
  page: camel_ae
  title: ...
  note: ...
  items:
    - name: loss                   # id: letters, digits, - and _
      label: D cut by the loss
      desc: optional one line
      run: ~/animimic-davis/camel/runs/loss        # stage1.json / stage1.npz
      seq: ~/animimic-davis/camel/seq_uniform      # folder with rigged.glb (default: run)
      views: ~/animimic-davis/camel/nv/loss/compare_views   # default: run/eval/compare_views
      scores: [~/animimic-davis/camel/compare/loss.json, ~/animimic-davis/camel/nv/loss/nv_vbench.json]
Scores may be eval/scores.json ("method/metric[/view]"), compare.py's {method: {metric}} or the nvmetrics tools'
{"scores": {method: {view: {metric}}}}; all end up as "method/metric[/view]".
"""
import argparse
import http.server
import json
import re
import shutil
import sys
import tempfile
from datetime import datetime
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from animamimic.pipeline.config import expand_variants, load_yaml  # noqa: E402

TEMPLATES = ROOT / "tools" / "site"
VIEWER = ROOT / "tools" / "viewer" / "viewer.html"


def slug(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(s)).strip("-") or "x"


# ---------------------------------------------------------------- scores

def flat_scores(path):
    """Any of the score files -> {"method/metric[/view]": number}."""
    d = json.loads(Path(path).read_text())
    out = {}
    if isinstance(d.get("scores"), dict):  # nvmetrics tools: {"scores": {method: {view: {metric: v}}}}
        for m, views in d["scores"].items():
            for v, ms in views.items():
                for k, x in ms.items():
                    if isinstance(x, (int, float)):
                        out[f"{m}/{k}/{v}"] = x
        return out
    for k, x in d.items():
        if isinstance(x, dict):  # compare.py: {method: {metric: v}}
            out.update({f"{k}/{kk}": xx for kk, xx in x.items() if isinstance(xx, (int, float))})
        elif isinstance(x, (int, float)):
            out[k] = x
    return out


def vlm_problems(views_dir_parent):
    """VLM answers that judged a frame abnormal: {"method/view": [problem, ...]} (from nv_vlm.json if present)."""
    out = {}
    for f in views_dir_parent:
        if not Path(f).exists():
            continue
        d = json.loads(Path(f).read_text()).get("scores", {})
        for m, views in d.items():
            for v, r in views.items():
                bad = [a.get("problem", "") for a in r.get("vlm_answers", []) if not a.get("normal")]
                if bad:
                    out[f"{m}/{v}"] = bad
    return out


# ---------------------------------------------------------------- items

def item_from(name, label, desc, run, seq=None, views=None, scores=None):
    run = Path(run).expanduser()
    return dict(name=slug(name), label=label or name, desc=desc or "", run=run,
                seq=Path(seq).expanduser() if seq else run,
                views=Path(views).expanduser() if views else run / "eval" / "compare_views",
                scores=[Path(s).expanduser() for s in (scores or [run / "eval" / "scores.json"])])


def pages_from_exp(cfg_path, machine):
    from animamimic.pipeline.runner import load_machine
    from run import machine_path
    cfg = load_yaml(cfg_path)
    site = cfg.get("site") or {}
    root = Path(load_machine(machine_path(machine))["work"]).expanduser() / "exp" / cfg["name"]
    variants = expand_variants(cfg)
    pages = []
    for inp in cfg.get("inputs") or {}:
        items = []
        for vname, ov in variants:
            link = root / inp / vname
            if not link.exists():
                print(f"  skip {inp}/{vname}: not run yet")
                continue
            desc = ", ".join(f"{k}: {v}" for k, v in ov.items()) or "base config"
            run = link.resolve()
            items.append(item_from(vname, (site.get("labels") or {}).get(vname), desc, run,
                                   scores=[run / "eval" / "scores.json", run / "eval" / "nv_vlm.json"]))
        title = site.get("title") or f"{cfg['name']} · {inp}"
        pages.append(dict(page=slug(f"{cfg['name']}-{inp}"), title=title, note=site.get("note", ""),
                          source=str(cfg_path), items=items))
    return pages


def page_from_list(path):
    d = load_yaml(path)
    items = [item_from(i["name"], i.get("label"), i.get("desc"), i["run"], i.get("seq"), i.get("views"),
                       i.get("scores")) for i in d["items"]]
    return [dict(page=slug(d.get("page") or Path(path).stem), title=d.get("title") or Path(path).stem,
                 note=d.get("note", ""), source=str(path), items=items)]


# ---------------------------------------------------------------- build

def copy_views(src, dst):
    """compare.py's views folder -> dst; returns its views.json (methods label -> dir, views key -> angle)."""
    vj = src / "views.json"
    if not vj.exists():
        return None
    meta = json.loads(vj.read_text())
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.rglob("*.mp4"):
        t = dst / f.relative_to(src)
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, t)
    return meta


def loss_curve(run):
    p = run / "stage1.json"
    if not p.exists():
        return None, {}
    j = json.loads(p.read_text())
    hist = [(h["iter"], h["loss"]) for h in j.get("history", []) if "loss" in h]
    info = {k: j[k] for k in ("joints_left", "iters_run") if k in j}
    rounds = [dict(iter=r.get("iter"), left=r.get("left"), loss=r.get("loss_after_refit"),
                   back=bool(r.get("rolled_back"))) for r in j.get("merge_rounds", [])]
    if rounds:
        info["rounds"] = rounds
    return hist, info


def build_page(site, page, do_3d=True, motion=True):
    out = site / page["page"]
    if out.exists():
        shutil.rmtree(out)
    (out / "media").mkdir(parents=True)
    items, views_meta = [], None
    for it in page["items"]:
        print(f"  {page['page']}/{it['name']}")
        scores = {}
        for s in it["scores"]:
            if s.exists():
                scores.update(flat_scores(s))
        vm = copy_views(it["views"], out / "media" / it["name"]) if it["views"].exists() else None
        views_meta = views_meta or vm
        hist, info = loss_curve(it["run"])
        nv = [s for s in it["scores"] if "vlm" in s.name] + [it["views"].parent / "nv_vlm.json"]
        items.append(dict(name=it["name"], label=it["label"], desc=it["desc"], scores=scores, views=vm is not None,
                          loss=hist, problems=vlm_problems(nv), **info))
    has_3d = False
    if do_3d:
        has_3d = build_3d(out / "3d", page["items"], motion)
    data = dict(page=page["page"], title=page["title"], note=page["note"], source=page["source"],
                built=datetime.now().strftime("%Y-%m-%d %H:%M"), views=views_meta, items=items, has_3d=has_3d)
    html = (TEMPLATES / "page.html").read_text()
    (out / "index.html").write_text(html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)
                                                 .replace("</", "<\\/")))
    (out / "page.json").write_text(json.dumps({k: data[k] for k in ("page", "title", "note", "built")}
                                              | {"items": [dict(name=i["name"], label=i["label"],
                                                                joints=i.get("joints_left")) for i in items]},
                                              ensure_ascii=False, indent=1))


def build_3d(dst, items, motion):
    from viewer import prepare
    dst.mkdir(parents=True, exist_ok=True)
    index = []
    with tempfile.TemporaryDirectory() as tmp:
        for it in items:
            if not (it["seq"] / "rigged.glb").exists():
                continue
            try:
                m = prepare(f"{it['name']}={it['run']}", motion=motion, cache=tmp, seq=it["seq"])
            except Exception as e:  # noqa: BLE001  (a broken run must not stop the site)
                print(f"    3D skipped for {it['name']}: {e}")
                continue
            shutil.copyfile(m["glb_path"], dst / f"{it['name']}.glb")
            if (dst.parent / "media" / it["name"] / "input.mp4").exists():  # the input video, shown beside the fit
                m["meta"]["video"] = f"../media/{it['name']}/input.mp4"
            m["meta"]["info"] = " · ".join(x for x in (it["label"], m["meta"].get("info")) if x)
            index.append({"name": it["name"], "url": f"{it['name']}.glb", "meta": m["meta"]})
    if not index:
        shutil.rmtree(dst)
        return False
    shutil.copyfile(VIEWER, dst / "index.html")
    (dst / "index.json").write_text(json.dumps(index, ensure_ascii=False))
    return True


def build_home(site):
    pages = sorted((json.loads(p.read_text()) for p in site.glob("*/page.json")), key=lambda p: p["built"],
                   reverse=True)
    html = (TEMPLATES / "home.html").read_text()
    (site / "index.html").write_text(html.replace("/*DATA*/null", json.dumps({"pages": pages}, ensure_ascii=False)
                                                  .replace("</", "<\\/")))
    print(f"home: {len(pages)} pages -> {site / 'index.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "serve", "home"])
    ap.add_argument("site", help="output folder of the website")
    ap.add_argument("configs", nargs="*", help="experiment configs (with -m) or hand-made run lists")
    ap.add_argument("-m", "--machine", help="machine config, for experiment configs")
    ap.add_argument("--no_3d", action="store_true")
    ap.add_argument("--no_motion", action="store_true", help="3D pages without the Stage 1 motion")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    site = Path(a.site).expanduser()
    if a.cmd == "serve":
        handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
        print(f"open http://localhost:{a.port}/  (on a server: ssh -L {a.port}:localhost:{a.port} <host>)")
        http.server.ThreadingHTTPServer((a.host, a.port), handler).serve_forever()
    site.mkdir(parents=True, exist_ok=True)
    for c in a.configs:
        cfg = load_yaml(c)
        if "steps" in cfg:
            if not a.machine:
                ap.error(f"{c} is an experiment config: give -m MACHINE")
            pages = pages_from_exp(c, a.machine)
        else:
            pages = page_from_list(c)
        for p in pages:
            build_page(site, p, do_3d=not a.no_3d, motion=not a.no_motion)
    build_home(site)


if __name__ == "__main__":
    main()

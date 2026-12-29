"""Run every (input, variant) chain of an experiment, sharing identical steps, on the free GPUs.

A step occurrence is identified by a hash of its name, its settings (after {ref} values are filled in), its
version and the hash of the step before it. Its folder is <work>/steps/<name>-<hash>; it is done when it holds
.step.json. So a variant that differs from another only from `stage1` on reuses the other's mesh, rig, tracks and
depth, and re-running an experiment re-runs only what changed. Each chain's last folder is linked as
<work>/exp/<experiment>/<input>/<variant>; every step folder is a complete sequence + run folder.
"""
import copy
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from .config import expand_variants, get_dotted, is_ref, step_settings, apply_overrides
from .steps import STEPS, Cmd, Ctx, link_tree, remove_view_entry

CODE = Path(__file__).resolve().parents[2]  # lida/


def git_rev():
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=CODE, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=CODE, capture_output=True,
                               text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


@dataclass
class Occurrence:
    """One step of one chain, before its hash is known (its settings may wait on another variant)."""
    step_id: str
    settings: dict
    chain: "Chain" = None


@dataclass
class Chain:
    input: str
    variant: str
    occ: list
    cursor: int = 0
    prev: str = None  # folder of the last finished step
    prev_hash: str = "root"
    failed: str = None
    dirs: dict = field(default_factory=dict)  # step_id -> folder


def plan(cfg, only_variants=None, only_inputs=None, until=None):
    chains = []
    inputs = cfg.get("inputs") or {}
    if not inputs:
        raise SystemExit("config has no inputs")
    for v_name, ov in expand_variants(cfg):
        if only_variants and v_name.split("[")[0] not in only_variants and v_name not in only_variants:
            continue
        vcfg = apply_overrides(cfg, ov)
        for i_name, icfg in inputs.items():
            if only_inputs and i_name not in only_inputs:
                continue
            ids = list(icfg.get("steps_list") or vcfg["steps"])
            if until:
                if until not in ids:
                    raise SystemExit(f"--until {until}: not a step of {v_name} ({ids})")
                ids = ids[:ids.index(until) + 1]
            occ = []
            for sid in ids:
                name = sid.split("@")[0]
                if name not in STEPS:
                    raise SystemExit(f"unknown step {name!r} in {v_name}; known: {sorted(STEPS)}")
                s = step_settings(vcfg, icfg, sid)
                if s.get("skip") or (STEPS[name].skip_if and STEPS[name].skip_if(s)):
                    continue
                occ.append(Occurrence(sid, s))
            c = Chain(i_name, v_name, occ)
            for o in occ:
                o.chain = c
            chains.append(c)
    return chains


class GPUs:
    """Pick the GPU with the most free memory that has enough; memory promised to a step that just started is
    held back for `hold` seconds, until the step has allocated it itself."""

    def __init__(self, ids=None, hold=120):
        self.ids, self.hold, self.lock, self.promised = ids, hold, threading.Lock(), []

    def free(self):
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        rows = [r.split(", ") for r in out.strip().splitlines()]
        return [(int(i), u, int(f)) for i, u, f in rows if self.ids is None or int(i) in self.ids]

    def take(self, need):
        with self.lock:
            now = time.time()
            self.promised = [p for p in self.promised if now - p[2] < self.hold]
            best = None
            for i, u, f in self.free():
                f -= sum(m for g, m, _ in self.promised if g == i)
                if f >= need and (best is None or f > best[2]):
                    best = (i, u, f)
            if best is None:
                return None
            self.promised.append((best[0], need, now))
            return best


class Runner:
    def __init__(self, cfg, machine, jobs=4, force=(), dry=False, gpu_ids=None, log=print):
        self.cfg, self.m, self.jobs, self.force, self.dry, self.log = cfg, machine, jobs, set(force), dry, log
        self.work = Path(machine["work"]).expanduser()
        self.exp = cfg.get("name") or "experiment"
        self.gpus = GPUs(gpu_ids, machine.get("gpu_hold_s", 120))
        self.lock = threading.Lock()
        self.running = {}  # hash -> thread
        self.done = {}  # hash -> folder
        self.failed = {}  # hash -> message
        self.oom_tries = {}  # hash -> CUDA out-of-memory retries so far (the GPUs are shared)
        self.rev = git_rev()

    # ---- identity -----------------------------------------------------------------------------------------------
    class Pending(Exception):
        pass

    def resolve(self, value, chains, input_name):
        """Fill {ref: variant/step, key: k} from that variant's finished step on the same input. Raises Pending while
        that step has not finished, RuntimeError if it cannot finish."""
        if is_ref(value):
            variant, sid = value["ref"].split("/", 1)
            src = [c for c in chains if c.variant == variant and c.input == input_name]
            if not src:
                raise RuntimeError(f"{value['ref']}: no such variant in this run (did --variants leave it out?)")
            src = src[0]
            if sid not in src.dirs:
                if src.failed or (src.cursor >= len(src.occ) and sid not in src.dirs):
                    raise RuntimeError(f"{value['ref']} failed or has no step {sid}")
                raise self.Pending()
            if self.dry:
                return f"<{value['ref']}:{value['key']}>"
            return get_dotted(json.load(open(src.dirs[sid] / STEPS[sid.split("@")[0]].result)), value["key"])
        if isinstance(value, dict):
            return {k: self.resolve(v, chains, input_name) for k, v in value.items()}
        return value

    def key(self, occ, settings, prev_hash):
        st = STEPS[occ.step_id.split("@")[0]]
        # gpu_mib only says when the step may start, not what it computes
        s = {k: v for k, v in settings.items() if k != "gpu_mib"}
        blob = json.dumps({"step": st.name, "v": st.version, "s": s, "prev": prev_hash}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    # ---- execution ----------------------------------------------------------------------------------------------
    def run(self, chains):
        while True:
            progressed, waiting = False, False
            for c in chains:
                if c.failed or c.cursor >= len(c.occ):
                    continue
                occ = c.occ[c.cursor]
                try:
                    settings = self.resolve(occ.settings, chains, c.input)
                except self.Pending:
                    waiting = True
                    continue
                except RuntimeError as e:
                    c.failed = str(e)
                    continue
                h = self.key(occ, settings, c.prev_hash)
                folder = self.work / "steps" / f"{occ.step_id.replace('@', '_')}-{h}"
                with self.lock:
                    if h in self.failed:
                        c.failed = self.failed[h]
                        continue
                    if h in self.done or (h not in self.running and self._is_done(folder, occ)):
                        if self.dry and h not in self.done:
                            self.log(f"[cached] {c.input}/{c.variant}: {occ.step_id} -> {folder.name}")
                        self.done[h] = folder
                        c.dirs[occ.step_id], c.prev, c.prev_hash = folder, folder, h
                        c.cursor += 1
                        progressed = True
                        continue
                    if h in self.running:
                        waiting = True
                        continue
                    if self.dry:
                        self.log(f"[plan] {c.input}/{c.variant}: {occ.step_id} -> {folder.name}")
                        self.done[h] = folder
                        c.dirs[occ.step_id], c.prev, c.prev_hash = folder, folder, h
                        c.cursor += 1
                        progressed = True
                        continue
                    if len(self.running) >= self.jobs:
                        waiting = True
                        continue
                    st = STEPS[occ.step_id.split("@")[0]]
                    gpu = None
                    if st.gpu_mib and not self.m.get("cpu_only"):
                        gpu = self.gpus.take(settings.get("gpu_mib", st.gpu_mib))
                        if gpu is None:
                            waiting = True
                            continue
                    t = threading.Thread(target=self._run_step, args=(occ, settings, h, folder, c.prev, gpu), daemon=True)
                    self.running[h] = t
                    t.start()
                    progressed = True
            if not progressed:
                if not waiting and not self.running:
                    break
                time.sleep(2 if self.running else 10)
        for c in chains:
            if c.prev and not self.dry:
                link = self.work / "exp" / self.exp / c.input / c.variant
                link.parent.mkdir(parents=True, exist_ok=True)
                if link.is_symlink():
                    link.unlink()
                link.symlink_to(c.prev)
                (link.parent / f"{c.variant}.steps.json").write_text(json.dumps(
                    {sid: str(d) for sid, d in c.dirs.items()}, indent=1))
        return chains

    def _is_done(self, folder, occ):
        if occ.step_id in self.force or occ.step_id.split("@")[0] in self.force:
            return False
        return (folder / ".step.json").exists()

    def _run_step(self, occ, settings, h, folder, prev, gpu):
        c = occ.chain
        label = f"{c.input}/{c.variant}: {occ.step_id}"
        lockf = None
        try:
            folder.parent.mkdir(parents=True, exist_ok=True)
            lockf = open(folder.with_suffix(".lock"), "w")
            fcntl.flock(lockf, fcntl.LOCK_EX)  # another runner process may be on the same step
            if (folder / ".step.json").exists() and occ.step_id not in self.force:
                self._finish(h, folder)
                return
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True)
            if prev:
                link_tree(prev, folder)
            st = STEPS[occ.step_id.split("@")[0]]
            ctx = Ctx(folder, settings, self.m, c.input, CODE)
            cmds = st.fn(ctx)
            for r in st.replaces:
                remove_view_entry(folder / r)
            env = {**os.environ, "PYTHONUNBUFFERED": "1", **{k: str(v) for k, v in (self.m.get("env") or {}).items()},
                   **{k: str(v) for k, v in (settings.get("env") or {}).items()}}  # a step's own env is in its hash
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu[1]
            self.log(f"[start] {label} -> {folder.name}" + (f" on gpu{gpu[0]} ({gpu[2]} MiB free)" if gpu else ""))
            t0 = time.time()
            with open(folder / ".log", "a") as logf:
                for cmd in cmds or []:
                    if callable(cmd):
                        logf.write(f"$ python: {getattr(cmd, '__name__', cmd)}\n")
                        logf.flush()
                        cmd(ctx)
                        continue
                    if not isinstance(cmd, Cmd):
                        cmd = Cmd(cmd)
                    e = dict(env)
                    cwd = CODE
                    for k, v in cmd.env.items():
                        if k == "__cwd__":
                            cwd = v
                        else:
                            e[k] = str(v).replace("{" + k + "}", env.get(k, ""))
                    logf.write("$ " + " ".join(cmd.argv) + "\n")
                    logf.flush()
                    p = subprocess.run(cmd.argv, cwd=cwd, env=e, stdout=logf, stderr=subprocess.STDOUT)
                    if p.returncode:
                        raise RuntimeError(f"exit {p.returncode}: {' '.join(cmd.argv[:3])} ... (see {folder}/.log)")
            for p in folder.rglob("*"):  # finished outputs are read-only: a later step that writes through a link fails
                if p.is_file() and not p.is_symlink():
                    p.chmod(p.stat().st_mode & 0o555)
            (folder / ".step.json").write_text(json.dumps({
                "step": occ.step_id, "settings": settings, "hash": h, "prev": str(prev) if prev else None,
                "seconds": round(time.time() - t0, 1), "code": self.rev, "host": os.uname().nodename,
                "gpu": gpu[0] if gpu else None, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                "experiment": self.exp, "first_used_by": f"{c.input}/{c.variant}"}, indent=1, default=str))
            self.log(f"[done]  {label} ({time.time() - t0:.0f} s)")
            self._finish(h, folder)
        except Exception as e:  # noqa: BLE001
            msg = f"{label}: {e}"
            tail = ""
            if (folder / ".log").exists():
                with open(folder / ".log", "rb") as f:
                    f.seek(max(0, f.seek(0, 2) - 8000))
                    tail = f.read().decode(errors="replace")
            oom = "CUDA out of memory" in tail or "OutOfMemoryError" in tail
            with self.lock:
                tries = self.oom_tries.get(h, 0)
                if oom and tries < self.m.get("oom_retries", 3):
                    self.oom_tries[h] = tries + 1
                    self.log(f"[oom]   {label}: CUDA out of memory, retry {tries + 1} when a GPU has room")
                    self.running.pop(h, None)  # the scheduler starts it again (the folder is cleared then)
                    return
            self.log(f"[FAIL]  {msg}")
            if folder.exists():
                (folder / ".failed").write_text(traceback.format_exc())
            with self.lock:
                self.failed[h] = msg
                self.running.pop(h, None)
        finally:
            if lockf:
                lockf.close()

    def _finish(self, h, folder):
        with self.lock:
            self.done[h] = folder
            self.running.pop(h, None)


def load_machine(path):
    from .config import load_yaml
    m = load_yaml(path)
    for k in ("work", "python"):
        if k not in m:
            raise SystemExit(f"machine config {path} has no {k}")
    base = Path(path).resolve().parent

    def place(v, hub_ids=False):  # ~ expanded; relative paths are relative to the machine file
        if v.startswith("~"):
            return str(Path(v).expanduser())
        if v.startswith("/") or (hub_ids and not v.startswith(".")):  # a model may be a hub id, e.g. tencent/Hunyuan3D-2
            return v
        return str((base / v).resolve())
    m["work"] = place(m["work"])
    for sec in ("python", "repos", "data", "models"):
        m[sec] = {k: place(v, sec == "models") if isinstance(v, str) and ("/" in v) else v
                  for k, v in (m.get(sec) or {}).items()}
    return m


def summary(chains):
    ok = [c for c in chains if not c.failed and c.cursor >= len(c.occ)]
    bad = [c for c in chains if c.failed]
    lines = [f"{len(ok)} of {len(chains)} chains finished"]
    lines += [f"  FAILED {c.input}/{c.variant}: {c.failed}" for c in bad]
    return "\n".join(lines), not bad and len(ok) == len(chains)


__all__ = ["plan", "Runner", "load_machine", "summary", "copy"]

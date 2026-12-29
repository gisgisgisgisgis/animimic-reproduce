"""Tiny GPU job dispatcher for a shared server: start each job on whichever GPU has room right now.

Jobs are lines appended to <dir>/jobs.jsonl at any time:
  {"name": "s1_bear_seed0", "mem": 8, "after": ["prep_bear"], "cmd": "bash ..."}
mem is the job's expected peak in GB. A job starts once every name in "after" has finished OK and some GPU has
mem + headroom GB free (as nvidia-smi reports, minus what our own just-started jobs have not allocated yet).
Several jobs may share a GPU. Jobs with "mem": 0 are CPU jobs and start without a GPU.
State: <dir>/state/<name>.{run,ok,fail}, logs in <dir>/logs/<name>.log. Stops when <dir>/STOP exists.

  python3 scripts/davis/gpu_queue.py outputs/davis/queue
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HEADROOM_GB = 1.5
WARMUP_S = 120  # a new job counts its full mem as used for this long, until nvidia-smi sees it
MAX_CPU_JOBS = 6


def gpu_free():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return {int(i): float(f) / 1024 for i, f in (line.split(",") for line in out.strip().splitlines())}


def main():
    d = Path(sys.argv[1])
    (d / "state").mkdir(parents=True, exist_ok=True)
    (d / "logs").mkdir(exist_ok=True)
    running = {}  # name -> (Popen, gpu, mem, start)
    while not (d / "STOP").exists():
        jobs = []
        if (d / "jobs.jsonl").exists():
            for line in open(d / "jobs.jsonl"):
                if line.strip():
                    jobs.append(json.loads(line))
        for name, (p, gpu, mem, t0) in list(running.items()):
            if p.poll() is not None:
                ok = p.returncode == 0
                (d / "state" / f"{name}.run").unlink(missing_ok=True)
                (d / "state" / f"{name}.{'ok' if ok else 'fail'}").write_text(f"{p.returncode} {time.time() - t0:.0f}s gpu{gpu}\n")
                print(f"{time.strftime('%H:%M:%S')} {'DONE' if ok else 'FAIL'} {name} gpu{gpu} {time.time() - t0:.0f}s", flush=True)
                del running[name]
        status = lambda n: next((s for s in ("ok", "fail") if (d / "state" / f"{n}.{s}").exists()), None)
        free = gpu_free()
        now = time.time()
        for _, gpu, mem, t0 in running.values():
            if gpu is not None and now - t0 < WARMUP_S:
                free[gpu] -= mem
        for job in jobs:
            n = job["name"]
            if n in running or status(n):
                continue
            deps = [status(a) for a in job.get("after", [])]
            if any(s == "fail" for s in deps):
                (d / "state" / f"{n}.fail").write_text("dependency failed\n")
                print(f"{time.strftime('%H:%M:%S')} SKIP {n} (dependency failed)", flush=True)
                continue
            if not all(s == "ok" for s in deps):
                continue
            mem = float(job.get("mem", 0))
            env = dict(os.environ)
            if mem > 0:
                pinned = job.get("gpus")
                cand = [g for g, f in free.items() if f >= mem + HEADROOM_GB and (pinned is None or g in pinned)]
                if not cand:
                    continue
                gpu = max(cand, key=lambda g: free[g])
                free[gpu] -= mem
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            else:
                if sum(1 for _, g, m, _ in running.values() if g is None) >= MAX_CPU_JOBS:
                    continue
                gpu = None
                env["CUDA_VISIBLE_DEVICES"] = ""
            log = open(d / "logs" / f"{n}.log", "w")
            p = subprocess.Popen(["bash", "-c", job["cmd"]], stdout=log, stderr=subprocess.STDOUT, env=env,
                                 cwd=job.get("cwd"), start_new_session=True)
            (d / "state" / f"{n}.run").write_text(f"pid {p.pid} gpu{gpu}\n")
            running[n] = (p, gpu, mem, time.time())
            print(f"{time.strftime('%H:%M:%S')} START {n} gpu{gpu} mem{mem:g}", flush=True)
        time.sleep(20)
    print("STOP file found; running jobs keep going", flush=True)


if __name__ == "__main__":
    main()

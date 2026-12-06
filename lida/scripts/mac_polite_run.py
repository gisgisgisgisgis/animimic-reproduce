"""Run a command on this Mac without disturbing the other experiments that share it (the EEG project's timing
probes and training pilots). Another experiment = a process outside our command whose working directory is under
one of the --guard folders and that runs Python or a shell script (*.sh).

--mode gpu (for anything that uses the GPU or a lot of memory): start only when no other experiment has run for
  --grace seconds and the GPU is idle; if one starts, kill our whole command (its memory is freed) and run it again
  once the machine is quiet. The command must be safe to rerun (skip the steps that are already done).
--mode cpu (CPU-only, a few GB): only the other experiments' timing probes (args matching --probe) keep it waiting;
  if a probe starts, our command is paused (SIGSTOP to its process group) until the probe has been gone for --grace
  seconds. Runs at nice 15 and starts only with at least --min_free % of memory free.

  python3 -I scripts/mac_polite_run.py --mode gpu --log outputs/x_polite.log -- zsh some_script.sh
Run from the repo root; needs only the standard library.
"""
import argparse
import os
import re
import signal
import subprocess
import sys
import time


def gpu_util():
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], capture_output=True, text=True,
                             timeout=20).stdout
    except Exception:
        return 0
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else 0


def free_mem_pct():
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout
        return int(re.search(r"free percentage: (\d+)%", out).group(1))
    except Exception:
        return 100


def others(guards, own_pgid, pattern=None):
    """[(pid, args)] of other experiments running under the guard folders (only those matching `pattern`)."""
    rows = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,args="], capture_output=True, text=True).stdout.splitlines()
    cand = {}
    for row in rows:
        parts = row.split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        pid, pgid, args = int(parts[0]), int(parts[1]), parts[2]
        if pgid == own_pgid or pid == os.getpid():
            continue
        argv = args.split()
        if "python" in os.path.basename(argv[0]) or any(a.endswith(".sh") for a in argv[:3]):
            if pattern is None or re.search(pattern, args):
                cand[pid] = args
    if not cand:
        return []
    out = subprocess.run(["lsof", "-a", "-d", "cwd", "-Fn", "-p", ",".join(map(str, cand))], capture_output=True,
                         text=True).stdout
    found, pid = [], None
    for line in out.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        elif line.startswith("n") and pid in cand and any(line[1:].startswith(g) for g in guards):
            found.append((pid, cand[pid][:120]))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gpu", "cpu"], required=True)
    ap.add_argument("--guard", action="append", default=None,
                    help="folder whose experiments get the machine first (default ~/Desktop/EEG_Tommy_shu)")
    ap.add_argument("--probe", default=r"probe", help="regex for the timing runs that also block CPU-only commands")
    ap.add_argument("--log", required=True)
    ap.add_argument("--grace", type=float, default=120.0, help="seconds the others must be gone before we (re)start")
    ap.add_argument("--gpu_idle", type=int, default=10, help="GPU utilization % below which the GPU counts as idle")
    ap.add_argument("--min_free", type=int, default=25, help="cpu mode: % of memory that must be free to start")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    guards = [os.path.realpath(os.path.expanduser(g)) for g in (args.guard or ["~/Desktop/EEG_Tommy_shu"])]
    pattern = None if args.mode == "gpu" else args.probe
    log = open(args.log, "a", buffering=1)

    def say(msg):
        log.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")

    def quiet(own_pgid):
        """Block until the others have been gone for --grace seconds (and, in gpu mode, the GPU is idle)."""
        t_free, said = None, False
        while True:
            busy = others(guards, own_pgid, pattern)
            if busy:
                t_free = None
                if not said:
                    say(f"waiting for: {busy[0][1]}")
                    said = True
            elif t_free is None:
                t_free = time.time()
            elif time.time() - t_free >= args.grace:
                if args.mode == "gpu":
                    u = []
                    for _ in range(6):
                        u.append(gpu_util())
                        time.sleep(5)
                    if max(u) >= args.gpu_idle:
                        say(f"GPU busy ({max(u)}%) with no guarded experiment; waiting")
                        t_free = time.time()
                        continue
                elif free_mem_pct() < args.min_free:
                    say("less than %d%% memory free; waiting" % args.min_free)
                    t_free = time.time()
                    continue
                return
            time.sleep(5)

    say(f"[{args.mode}] waiting to start: {' '.join(cmd)}")
    state = {"pgid": None}

    def forward(signum, _frame):
        if state["pgid"]:
            for s in (signal.SIGCONT, signum):
                try:
                    os.killpg(state["pgid"], s)
                except ProcessLookupError:
                    pass
        sys.exit(128 + signum)
    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)

    attempt = 0
    while True:
        quiet(-1)
        attempt += 1
        proc = subprocess.Popen(cmd, start_new_session=True,
                                preexec_fn=(lambda: os.nice(15)) if args.mode == "cpu" else None)
        state["pgid"] = pgid = proc.pid
        say(f"started pid {pgid} (attempt {attempt})")
        killed, t_pause, paused_total = False, None, 0.0
        while proc.poll() is None:
            busy = others(guards, pgid, pattern)
            if busy and args.mode == "gpu":
                say(f"another experiment started ({busy[0][1]}); stopping ours to rerun later")
                for s, wait in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
                    try:
                        os.killpg(pgid, s)
                    except ProcessLookupError:
                        break
                    t0 = time.time()
                    while proc.poll() is None and time.time() - t0 < wait:
                        time.sleep(1)
                    if proc.poll() is not None:
                        break
                proc.wait()
                killed = True
                break
            if busy and t_pause is None:
                os.killpg(pgid, signal.SIGSTOP)
                t_pause = time.time()
                say(f"paused for: {busy[0][1]}")
            elif t_pause is not None and not busy:
                quiet(pgid)
                os.killpg(pgid, signal.SIGCONT)
                paused_total += time.time() - t_pause
                say(f"resumed after {time.time() - t_pause:.0f}s")
                t_pause = None
            time.sleep(3)
        if killed:
            continue
        say(f"exit {proc.returncode}" + (f"; paused {paused_total:.0f}s in all" if paused_total else ""))
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()

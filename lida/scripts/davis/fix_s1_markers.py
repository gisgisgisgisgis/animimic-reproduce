"""Stage 1 jobs started before step.sh was edited die on a bash syntax error after stage1.npz is written.
Turn those .fail markers into .ok (only if the log shows the last iteration and the npz exists), and clear the
dependency-failed markers of their downstream jobs so the dispatcher runs them."""
import re
from pathlib import Path

Q = Path("outputs/davis/queue")
fixed = []
for f in Q.glob("state/s1_*.fail"):
    name = f.stem
    _, a, s = name.split("_")
    lp = Q / "logs" / f"{name}.log"
    if not lp.exists():
        continue
    log = lp.read_text()
    if "iter=2999" in log and "syntax error" in log and Path(f"outputs/davis/runs/{a}/seed{s}/stage1.npz").exists():
        f.rename(f.with_suffix(".ok"))
        fixed.append(name)
        for d in (f"arap_{a}_{s}", f"fem_{a}_{s}", f"cmp_{a}_{s}"):
            m = Q / "state" / f"{d}.fail"
            if m.exists() and "dependency failed" in m.read_text():
                m.unlink()
print("fixed:", fixed)

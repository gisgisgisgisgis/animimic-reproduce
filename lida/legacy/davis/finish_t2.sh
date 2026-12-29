#!/usr/bin/env bash
# Safety net for the TRELLIS.2 + CoWTracker round, independent of gpu_queue.py: if the dispatcher has died (e.g. the
# Claude Code session that started it was closed), still render the three-way compare video (Stage 1 | S1+ARAP |
# S1+FEM) once each FEM run has written fem/stage2.npz. If the dispatcher is alive it does this itself within a minute,
# so this script waits 10 min after stage2.npz appears and skips anything already compared or being compared.
# Start detached:  setsid nohup bash scripts/davis/finish_t2.sh >> outputs/davis/queue/finisher.log 2>&1 &
cd "$(dirname "$0")/../.."
PY=/home/kai1115/code/animimic-tp/venvs/main/bin/python
todo=(bear_0 bear_1 cows_0 cows_1 elephant_0 elephant_1 rhino_0 rhino_1)
while [ ${#todo[@]} -gt 0 ]; do
  left=()
  for k in "${todo[@]}"; do
    a=${k%_*}; s=${k#*_}
    run=outputs/davis/runs_t2/$a/seed$s; out=outputs/davis/compare_t2/${a}_seed$s
    if [ -s $out.json ]; then echo "$(date +%T) $k compared"; continue; fi
    if [ -s $run/fem/stage2.npz ] && [ $(( $(date +%s) - $(stat -c %Y $run/fem/stage2.npz) )) -gt 600 ] \
       && ! pgrep -f "compare_t2/${a}_seed$s" >/dev/null; then
      gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
      echo "$(date +%T) $k: dispatcher did not compare it; running compare.py on gpu$gpu"
      CUDA_VISIBLE_DEVICES=$gpu $PY scripts/davis/compare.py --seq data/davis_t2_$a --run $run --out $out \
        > outputs/davis/queue/logs/finisher_cmp_$k.log 2>&1 && echo "$(date +%T) $k done" || echo "$(date +%T) $k compare FAILED"
      continue  # one attempt only
    fi
    if [ ! -s $run/fem/stage2.npz ] && ! pgrep -f "step_t2.sh stage2 $a $s\$" >/dev/null; then
      echo "$(date +%T) $k: FEM process is gone and wrote no stage2.npz (failed?); giving up on it"; continue
    fi
    left+=($k)
  done
  todo=("${left[@]}")
  [ ${#todo[@]} -gt 0 ] && sleep 120
done
echo "$(date +%T) finished (see above for any FAILED or giving up)"

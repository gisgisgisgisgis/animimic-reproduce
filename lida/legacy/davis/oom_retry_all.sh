#!/usr/bin/env bash
# Requeue any queue job that died of CUDA OOM (the GPUs are shared and other users' memory grows), up to 3 times per
# job, and clear the "dependency failed" markers it caused so the downstream jobs run too. gpu_queue.py restarts the
# job as soon as a GPU has room. Run detached:
#   setsid nohup bash scripts/davis/oom_retry_all.sh >> outputs/davis/queue/oom_retry.log 2>&1 < /dev/null & disown
cd "$(dirname "$0")/../../outputs/davis/queue"
mkdir -p logs/oom
declare -A tries
while [ ! -e STOP_RETRY ]; do
  for f in state/*.fail; do
    [ -e "$f" ] || continue
    n=$(basename "$f" .fail)
    grep -q OutOfMemoryError "logs/$n.log" 2>/dev/null || continue
    [ "${tries[$n]:-0}" -lt 3 ] || continue
    tries[$n]=$(( ${tries[$n]:-0} + 1 ))
    mv "logs/$n.log" "logs/oom/${n}_$(date +%H%M%S).log"
    rm -f "$f"
    grep -l "^dependency failed" state/*.fail 2>/dev/null | xargs -r rm -f
    echo "$(date +%T) requeued $n after CUDA OOM (retry ${tries[$n]}/3)" | tee -a dispatcher.log
  done
  sleep 30
done

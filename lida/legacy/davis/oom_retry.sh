#!/usr/bin/env bash
# Requeue t2fem jobs that died of CUDA OOM (another user's process on the shared GPU grew), up to 3 times each.
# gpu_queue.py then restarts them as soon as their pinned GPU has room again. Run detached:
#   setsid nohup bash scripts/davis/oom_retry.sh >> outputs/davis/queue/oom_retry.log 2>&1 < /dev/null & disown
cd "$(dirname "$0")/../../outputs/davis/queue"
declare -A tries
while ls state/t2fem_*.ok state/t2fem_*.fail state/t2fem_*.run 2>/dev/null | grep -q . && \
      [ $(ls state/t2fem_*.ok 2>/dev/null | wc -l) -lt 8 ]; do
  for f in state/t2fem_*.fail; do
    [ -e "$f" ] || continue
    n=$(basename $f .fail); k=${n#t2fem_}
    if grep -q OutOfMemoryError logs/$n.log 2>/dev/null && [ ${tries[$k]:-0} -lt 3 ]; then
      tries[$k]=$(( ${tries[$k]:-0} + 1 ))
      mv logs/$n.log logs/cancelled_1337/${n}_oom$(date +%H%M).log
      rm -f $f state/t2cmp_$k.fail
      echo "$(date +%T) requeued $n after CUDA OOM (retry ${tries[$k]}/3)" | tee -a dispatcher.log
    fi
  done
  sleep 30
done
echo "$(date +%T) oom_retry exiting"

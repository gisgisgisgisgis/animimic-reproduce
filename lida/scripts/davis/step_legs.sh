#!/usr/bin/env bash
# Shape refinement with the whole clip (scripts/davis/refine_shape.py), then the usual ARAP and comparison.
#   bash scripts/davis/step_legs.sh ref|pose|bake|arap|cmp <animal> <seed> [ref|pose]
# legs = step_ref2.sh plus --legs (near legs on their tracks, far legs searched). Starts from runs_bon.
set -euo pipefail
cd "$(dirname "$0")/../.."
step=$1; a=$2; s=$3; v=${4:-legs}
PY=${ANIMAMIMIC_TP:-/home/kai1115/code/animimic-tp}/venvs/main/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
Q=data/davis_bon_$a; [ $v = legs ] && [ $step != pose ] && Q=data/davis_legs_${a}_s$s
O=outputs/davis/runs_$v/$a/seed$s
case $step in
  ref)  $PY scripts/davis/refine_shape.py --seq data/davis_bon_$a --run outputs/davis/runs_bon/$a/seed$s --animal $a --seed $s \
          --out outputs/davis/runs_legs/$a/seed$s --out_seq $Q --safe_shape --smooth_lambda 300 --legs ;;
  pose) $PY scripts/davis/refine_shape.py --seq data/davis_bon_$a --run outputs/davis/runs_bon/$a/seed$s --animal $a --seed $s \
          --out outputs/davis/runs_pose/$a/seed$s --no_shape ;;
  bake) $PY scripts/bake_texture.py --seq $Q ;;
  arap) $PY scripts/arap_refine.py --seq $Q --result $O/stage1.npz --out $O/stage1_arap.npz --lam 0.01 ;;
  cmp)  $PY scripts/davis/compare.py --seq $Q --run $O --out outputs/davis/compare_${v}_s1arap/${a}_seed$s ;;
  *) echo "unknown step $step"; exit 2 ;;
esac

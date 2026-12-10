#!/usr/bin/env bash
# Automatic leg pipeline: limb_pose.py, then refine_shape.py --limbs, bake, ARAP, comparison. Starts from runs_bon.
#   bash scripts/davis/step_limbs.sh pose|ref|bake|arap|cmp <animal> <seed> [none|hand]     (occluders: none = fully automatic)
set -euo pipefail
cd "$(dirname "$0")/../.."
step=$1; a=$2; s=$3; o=${4:-none}; v=limbs; [ $o = hand ] && v=limbshand
PY=${ANIMAMIMIC_TP:-/home/kai1115/code/animimic-tp}/venvs/main/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
Q=data/davis_${v}_${a}_s$s; O=outputs/davis/runs_$v/$a/seed$s
case $step in
  pose) $PY scripts/davis/limb_pose.py --seq data/davis_bon_$a --run outputs/davis/runs_bon/$a/seed$s --animal $a --occluder $o --out $O/init ;;
  ref)  $PY scripts/davis/refine_shape.py --seq data/davis_bon_$a --run $O/init --limbs $O/init/limbs.npz --animal $a --seed $s \
          --occluder $o --out $O --out_seq $Q --safe_shape --smooth_lambda 300 ;;
  bake) $PY scripts/bake_texture.py --seq $Q ;;
  arap) $PY scripts/arap_refine.py --seq $Q --result $O/stage1.npz --out $O/stage1_arap.npz --lam 0.01 ;;
  cmp)  $PY scripts/davis/compare.py --seq $Q --run $O --out outputs/davis/compare_${v}_s1arap/${a}_seed$s ;;
  *) echo "unknown step $step"; exit 2 ;;
esac

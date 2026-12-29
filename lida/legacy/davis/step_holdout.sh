#!/usr/bin/env bash
# The same fits with 20% of the tracks hidden (ANIMAMIMIC_HOLDOUT, see animamimic/sequence.py), for scripts/davis/eval_holdout.py.
# Writes outputs/davis/holdout/runs_<method>/<animal>/seed<s> and data/davis_ho_<method>_<animal>_s<s>; nothing else changes.
#   bash scripts/davis/step_holdout.sh bon|bonarap|pose|posearap|ref2|ref2arap|limbspose|limbsref|limbsarap <animal> <seed>
set -euo pipefail
cd "$(dirname "$0")/../.."
step=$1; a=$2; s=$3
PY=${ANIMAMIMIC_TP:-/home/kai1115/code/animimic-tp}/venvs/main/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 ANIMAMIMIC_HOLDOUT=0.2
H=outputs/davis/holdout; B=data/davis_bon_$a
COMMON=(--seq $B --device cuda --backend raster --image_size 384 --sigma 1e-5 --batch_frames 4 --depth_norm per_frame --skin_smooth 30)
case $step in
  bon)      mkdir -p $H/runs_bon/$a/seed$s
            $PY scripts/run_animamimic.py "${COMMON[@]}" --out $H/runs_bon/$a/seed$s --seed $s --w_rigid 10 --iters 3000 --trans_max 0.01 --w_reg 1000 ;;
  bonarap)  $PY scripts/arap_refine.py --seq $B --result $H/runs_bon/$a/seed$s/stage1.npz --out $H/runs_bon/$a/seed$s/stage1_arap.npz --lam 0.01 ;;
  pose)     $PY scripts/davis/refine_shape.py --seq $B --run $H/runs_bon/$a/seed$s --animal $a --seed $s --out $H/runs_pose/$a/seed$s --no_shape ;;
  posearap) $PY scripts/arap_refine.py --seq $B --result $H/runs_pose/$a/seed$s/stage1.npz --out $H/runs_pose/$a/seed$s/stage1_arap.npz --lam 0.01 ;;
  ref2)     $PY scripts/davis/refine_shape.py --seq $B --run $H/runs_bon/$a/seed$s --animal $a --seed $s --out $H/runs_ref2/$a/seed$s \
              --out_seq data/davis_ho_ref2_${a}_s$s --safe_shape --smooth_lambda 300 ;;
  ref2arap) $PY scripts/arap_refine.py --seq data/davis_ho_ref2_${a}_s$s --result $H/runs_ref2/$a/seed$s/stage1.npz \
              --out $H/runs_ref2/$a/seed$s/stage1_arap.npz --lam 0.01 ;;
  limbspose) $PY scripts/davis/limb_pose.py --seq $B --run $H/runs_bon/$a/seed$s --animal $a --occluder none --out $H/runs_limbs/$a/seed$s/init ;;
  limbsref) O=$H/runs_limbs/$a/seed$s
            $PY scripts/davis/refine_shape.py --seq $B --run $O/init --limbs $O/init/limbs.npz --animal $a --seed $s --occluder none \
              --out $O --out_seq data/davis_ho_limbs_${a}_s$s --safe_shape --smooth_lambda 300 ;;
  limbsarap) $PY scripts/arap_refine.py --seq data/davis_ho_limbs_${a}_s$s --result $H/runs_limbs/$a/seed$s/stage1.npz \
              --out $H/runs_limbs/$a/seed$s/stage1_arap.npz --lam 0.01 ;;
  *) echo "unknown step $step"; exit 2 ;;
esac

#!/bin/zsh
# After Stage 1 on the GPU server for the Blender 39-joint rig: fetch, ARAP, scores, leg crossing.
#   zsh scripts/real/finish_blender_rig.sh [run name ...]   (from the repo root; set ANIMAMIMIC_HOST and
#   ANIMAMIMIC_REMOTE_ROOT first; default: the plain run)
D=data/real_camel_trellis2_blender
H=${ANIMAMIMIC_HOST:?set ANIMAMIMIC_HOST}; R=${ANIMAMIMIC_REMOTE_ROOT:?set ANIMAMIMIC_REMOTE_ROOT}
for n in ${@:-real_camel_trellis2_blender}; do
  O=outputs/$n; mkdir -p $O
  scp -q -o BatchMode=yes "$H:$R/stage1/$n/*" $O/ || { echo "FETCH_FAIL $n"; continue; }
  scp -q -o BatchMode=yes $H:$R/stage1/$n.log $O/stage1.log
  .venv/bin/python scripts/arap_refine.py --seq $D --result $O/stage1.npz --out $O/stage1_arap.npz --lam 0.01 > $O/arap.log 2>&1; tail -1 $O/arap.log
  .venv/bin/python tests/compare_with_paper.py --seq $D --paper $D/input_video.mp4 --result $O/stage1_arap.npz $O/stage1.npz --texture baked --size 512 --sigma 1e-6 --out $O/compare > $O/compare.log 2>&1 || echo "COMPARE_FAIL $n"
  .venv/bin/python tests/surface_distortion.py --seq $D --result $O/stage1.npz $O/stage1_arap.npz --out $O/surface_distortion.json > $O/distortion.log 2>&1 || echo "DIST_FAIL $n"
  .venv/bin/python tests/leg_crossing.py --seq $D --result $O/stage1_arap.npz --out $O/leg_crossing.json > $O/crossing.log 2>&1 || echo "CROSS_FAIL $n"
  .venv/bin/python tests/rescore_same_model.py --seq $D --out $O/rescore_vgg --net vgg --texture baked --size 512 --sigma 1e-6 --result $O/stage1.npz $O/stage1_arap.npz > $O/vgg.log 2>&1 || echo "VGG_FAIL $n"
  .venv/bin/python tests/leg_tilt.py --seq $D --result $O/stage1.npz $O/stage1_arap.npz --out $O/leg_tilt.json > $O/tilt.log 2>&1 || echo "TILT_FAIL $n"
done

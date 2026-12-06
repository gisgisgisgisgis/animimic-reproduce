#!/bin/zsh
# After Stage 1 or Stage 2 on the GPU server for a Blender-made rig: fetch, ARAP, scores, leg crossing and lean.
#   zsh scripts/real/finish_blender_rig.sh [name[:sequence] ...]   (from the repo root; set ANIMAMIMIC_HOST and
#   ANIMAMIMIC_REMOTE_ROOT first; default: real_camel_trellis2_blender)
# The sequence of run <name> is data/<sequence>, by default data/<name> (minus _hinge for a leg-hinge run).
# STAGE=stage2 fetches <remote>/stage2/<name> into outputs/<name>_stage2 instead of stage1 into outputs/<name>.
# PAPER=<video> is the comparison video for compare_with_paper.py (default: the sequence's input_video.mp4; the
# paper's own result for its clips, e.g. PAPER=data/paper_refs/ours_4.mp4).
H=${ANIMAMIMIC_HOST:?set ANIMAMIMIC_HOST}; R=${ANIMAMIMIC_REMOTE_ROOT:?set ANIMAMIMIC_REMOTE_ROOT}
ST=${STAGE:-stage1}
for arg in ${@:-real_camel_trellis2_blender}; do
  n=${arg%%:*}; s=${arg#*:}; [ "$s" = "$arg" ] && s=${n%_hinge}
  D=data/$s; O=outputs/$n; [ $ST = stage1 ] || O=outputs/${n}_$ST; mkdir -p $O
  PV=${PAPER:-$D/input_video.mp4}
  scp -q -o BatchMode=yes "$H:$R/$ST/$n/*" $O/ || { echo "FETCH_FAIL $n"; continue; }
  scp -q -o BatchMode=yes $H:$R/$ST/$n.log $O/$ST.log
  .venv/bin/python scripts/arap_refine.py --seq $D --result $O/$ST.npz --out $O/${ST}_arap.npz --lam 0.01 > $O/arap.log 2>&1; tail -1 $O/arap.log
  .venv/bin/python tests/compare_with_paper.py --seq $D --paper $PV --result $O/${ST}_arap.npz $O/$ST.npz --texture baked --size 512 --sigma 1e-6 --out $O/compare > $O/compare.log 2>&1 || echo "COMPARE_FAIL $n"
  .venv/bin/python tests/surface_distortion.py --seq $D --result $O/$ST.npz $O/${ST}_arap.npz --out $O/surface_distortion.json > $O/distortion.log 2>&1 || echo "DIST_FAIL $n"
  .venv/bin/python tests/leg_crossing.py --seq $D --result $O/${ST}_arap.npz --out $O/leg_crossing.json > $O/crossing.log 2>&1 || echo "CROSS_FAIL $n"
  .venv/bin/python tests/rescore_same_model.py --seq $D --out $O/rescore_vgg --net vgg --texture baked --size 512 --sigma 1e-6 --result $O/$ST.npz $O/${ST}_arap.npz > $O/vgg.log 2>&1 || echo "VGG_FAIL $n"
  .venv/bin/python tests/leg_tilt.py --seq $D --result $O/$ST.npz $O/${ST}_arap.npz --out $O/leg_tilt.json > $O/tilt.log 2>&1 || echo "TILT_FAIL $n"
done

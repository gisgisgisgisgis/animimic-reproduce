#!/bin/zsh
# Re-render and re-score an existing Stage 1 result with another texture (no GPU, no new fit):
#   PAPER=<video> zsh scripts/selfmesh/rescore_texture.sh <run> <seq with the new texture> <new run name>   (repo root)
# Copies outputs/<run>/stage1{,_arap}.npz into outputs/<new run> and runs compare_with_paper.py and
# rescore_same_model.py (vgg) on data/<seq>; the surface metrics do not depend on the texture and are not repeated.
set -e
RUN=$1 S=$2 NEW=$3
D=data/$S; O=outputs/$NEW
PV=${PAPER:-$D/input_video.mp4}
mkdir -p $O
cp outputs/$RUN/stage1.npz outputs/$RUN/stage1_arap.npz $O/
.venv/bin/python tests/compare_with_paper.py --seq $D --paper $PV --result $O/stage1_arap.npz $O/stage1.npz --texture baked --size 512 --sigma 1e-6 --out $O/compare > $O/compare.log 2>&1 || echo "COMPARE_FAIL $NEW"
.venv/bin/python tests/rescore_same_model.py --seq $D --out $O/rescore_vgg --net vgg --texture baked --size 512 --sigma 1e-6 --result $O/stage1.npz $O/stage1_arap.npz > $O/vgg.log 2>&1 || echo "VGG_FAIL $NEW"
cp outputs/$RUN/surface_distortion.json $O/ 2>/dev/null || true
echo "RESCORE_DONE $NEW"

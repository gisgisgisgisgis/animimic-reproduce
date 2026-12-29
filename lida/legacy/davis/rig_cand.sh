#!/usr/bin/env bash
# UniRig on one best-of-N candidate, for the rig-aware mesh pick (scripts/davis/rig_audit.py, pick_rigaware.py).
#   bash scripts/davis/rig_cand.sh <animal> <candidate, e.g. f07_s3> [unirig seed=0]
#   -> outputs/davis/rig_cands/<animal>/<candidate>/s<seed>/rigged.glb
# The candidate's shape.obj (TRELLIS.2 frame: y up, longest side 1) is rigged as it is, without the camera-fit yaw.
set -euo pipefail
cd "$(dirname "$0")/../.."
a=$1; c=$2; s=${3:-0}
TP=${ANIMAMIMIC_TP:-/home/kai1115/code/animimic-tp}
O=$(pwd)/outputs/davis/rig_cands/$a/$c/s$s; mkdir -p $O
IN=$O/../input_baked.glb
if [ ! -s $IN ]; then
  $TP/venvs/main/bin/python -c "
import trimesh; m = trimesh.load('outputs/davis/best_of_n/$a/$c/shape.obj', process=False, force='mesh'); m.export('$O/../input.glb')"
  $TP/venvs/unirig/bin/python scripts/prep_00a_bake_mesh.py $O/../input.glb $IN
fi
export PATH=$TP/venvs/unirig/bin:$PATH
cd $TP/UniRig
bash launch/inference/generate_skeleton.sh --input "$IN" --output "$O/skeleton.fbx" --seed $s
bash launch/inference/generate_skin.sh --input "$O/skeleton.fbx" --output "$O/skin.fbx" --seed $s
bash launch/inference/merge.sh --source "$O/skin.fbx" --target "$IN" --output "$O/rigged.glb"
[ -s $O/rigged.glb ] || { echo "UniRig wrote no rigged.glb"; exit 1; }

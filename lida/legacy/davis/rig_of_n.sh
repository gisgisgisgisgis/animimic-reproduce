#!/usr/bin/env bash
# UniRig with another sampling seed on the best-of-N mesh, for scripts/davis/rig_pick.py.
#   bash scripts/davis/rig_of_n.sh <animal> <unirig seed> [bon|af]   -> outputs/davis/rig_of_n[_af]/<animal>/s<seed>/rigged.glb
set -euo pipefail
cd "$(dirname "$0")/../.."
a=$1; s=$2; v=${3:-bon}
TP=${ANIMAMIMIC_TP:-/home/kai1115/code/animimic-tp}
O=$(pwd)/outputs/davis/rig_of_n$([ $v = bon ] || echo _$v)/$a/s$s; mkdir -p $O
IN=$(pwd)/data/davis_${v}_$a/input_baked.glb
export PATH=$TP/venvs/unirig/bin:$PATH
cd $TP/UniRig
bash launch/inference/generate_skeleton.sh --input "$IN" --output "$O/skeleton.fbx" --seed $s
bash launch/inference/generate_skin.sh --input "$O/skeleton.fbx" --output "$O/skin.fbx" --seed $s
bash launch/inference/merge.sh --source "$O/skin.fbx" --target "$IN" --output "$O/rigged.glb"
[ -s $O/rigged.glb ] || { echo "UniRig wrote no rigged.glb"; exit 1; }

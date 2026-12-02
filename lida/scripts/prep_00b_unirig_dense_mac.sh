#!/usr/bin/env bash
# UniRig skinning + merge for a denser skeleton (scripts/densify_skeleton.py adds joints), on the Mac.
# Needs a finished prep_00_unirig_mac.sh run on <src> (its skeleton/raw_data.npz, input_baked.glb, and the Mac configs).
# The 5th argument (or DENSIFY_ARGS) goes to densify_skeleton.py; a bare number means --mode split --cuts <n>.
#   bash scripts/prep_00b_unirig_dense_mac.sh third_party/UniRig third_party/venvs/unirig data/real_camel data/real_camel_dense 1
#   DENSIFY_ARGS="--mode uniform --spacing 0.08 --rig_glb data/real_camel/rigged.glb --tet data/real_camel/tet.npz" \
#     bash scripts/prep_00b_unirig_dense_mac.sh third_party/UniRig third_party/venvs/unirig data/real_camel data/real_camel_uniform
set -euo pipefail
ACCEL=${ACCEL:-cpu}
UNIRIG=$(cd "$1" && pwd)
PY=$(cd "$2" && pwd)/bin/python
SRC=$(cd "$3" && pwd)
mkdir -p "$4"
DST=$(cd "$4" && pwd)
DENSIFY_ARGS=${DENSIFY_ARGS:---mode split --cuts ${5:-1}}
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONPATH="$HERE/mac_shims:${PYTHONPATH:-}"

cp "$SRC/input_baked.glb" "$SRC/skeleton.fbx" "$DST/"
# uniform mode reads the glb, so densify runs in the project venv
"$HERE/../.venv/bin/python" "$HERE/densify_skeleton.py" --src "$SRC/skeleton/raw_data.npz" --dst "$DST/skeleton/raw_data.npz" $DENSIFY_ARGS

cd "$UNIRIG"
[ -f configs/task/mac_skin.yaml ] || { echo "Run prep_00_unirig_mac.sh once first: it writes the Mac configs."; exit 1; }
# --input only names the npz folder (<DST>/skeleton/); the dense raw_data.npz there is what gets skinned.
"$PY" run.py --task=configs/task/mac_skin.yaml --seed=12345 --input="$DST/skeleton.fbx" --output="$DST/skin.fbx" \
  --npz_dir=tmp --data_name=raw_data.npz
[ -f "$DST/skin.fbx" ] || { echo "UniRig produced no skin; see the error above."; exit 1; }
"$PY" -m src.inference.merge --require_suffix=obj,fbx,FBX,dae,glb,gltf,vrm --num_runs=1 --id=0 \
  --source="$DST/skin.fbx" --target="$DST/input_baked.glb" --output="$DST/rigged.glb"
"$HERE/../.venv/bin/python" "$HERE/../tests/rig_alignment_check.py" "$SRC/rigged.glb" "$DST/rigged.glb"
echo "Wrote $DST/rigged.glb"

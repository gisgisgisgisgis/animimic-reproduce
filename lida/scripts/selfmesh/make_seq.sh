#!/bin/zsh
# A fitted self-built mesh (fit_selfmesh.py json) -> a sequence folder run_animamimic.py can use:
#   [VOXEL=0.0011] zsh scripts/selfmesh/make_seq.sh <species> <fit.json> <source seq> <new seq> <out prefix>   (repo root)
# <source seq>: the prepared sequence the fit used (frames, masks, tracks, depth, frame0, camera.json of the video).
# Steps: mesh + skin weights in the video's world frame (build_fitted.py), rigged.glb (Blender), camera.json for the
# normalised mesh, texture bake from frame 0 (bake_texture.py), part colours (recolor_selfmesh.py: mouth, tongue,
# eyes texel by texel, lids, nose), rigged.glb again with the atlas UVs and the texture embedded (Stage 1 renders
# rigged.glb's own texture), joint_limits.json (make_limits.py). Run it on the Mac CPU (mac_polite_run.py).
set -e
SP=$1 FIT=$2 SRC=$3 S=$4 O=$5
PY=.venv/bin/python
BL=/Applications/Blender.app/Contents/MacOS/Blender
mkdir -p $S $(dirname $O)
for f in frames masks tracks.npz depth.npz frame0.png frame0_mask.png reference.png reference_mask.png video.mp4 \
         input_video.mp4; do
  [ -e $SRC/$f ] && [ ! -e $S/$f ] && cp -R $SRC/$f $S/
done
cp $SRC/camera.json $S/camera_video.json
$PY scripts/selfmesh/build_fitted.py --species $SP --fit $FIT --out ${O}_fitted.npz --camera $SRC/camera.json --voxel ${VOXEL:-0.0011}
cp ${O}_fitted_camera.json $S/camera.json
$BL -b --factory-startup --python scripts/selfmesh/blender_selfmesh.py -- ${O}_fitted.npz --world 1 \
  --export $PWD/$S/rigged.glb -t 6 > ${O}_export.log 2>&1
$PY scripts/bake_texture.py --seq $S > ${O}_bake.log 2>&1
rm -f $S/texture_baked_raw.png
$PY scripts/selfmesh/recolor_selfmesh.py --seq $S --npz ${O}_fitted.npz --species $SP
$PY scripts/selfmesh/atlas_npz.py --seq $S --npz ${O}_fitted.npz --out ${O}_atlas.npz
cp $S/rigged.glb ${O}_rigged_notex.glb
cp $S/texture_baked.npz ${O}_texture_baked_notex.npz
$BL -b --factory-startup --python scripts/selfmesh/blender_selfmesh.py -- ${O}_atlas.npz --world 1 \
  --texture $PWD/$S/texture_baked.png --export $PWD/$S/rigged.glb -t 6 > ${O}_export_tex.log 2>&1
$PY - $S <<'EOF'
import sys
import numpy as np
sys.path.insert(0, ".")
from animamimic.gltf_rig import RiggedGLB
seq = sys.argv[1]
g = RiggedGLB(seq + "/rigged.glb")
np.savez(seq + "/texture_baked.npz", uv=g.uv.astype(np.float32), faces=g.faces.astype(np.int64),
         src_idx=np.arange(len(g.verts)))
print("rigged.glb with texture:", g.verts.shape, g.faces.shape, len(g.joint_nodes), "joints")
EOF
$PY scripts/selfmesh/make_limits.py --npz ${O}_fitted.npz --fit $FIT --species $SP --out $S/joint_limits.json
echo "MAKE_SEQ_DONE $S"

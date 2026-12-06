#!/bin/zsh
# CPU part of preparing DAVIS clips, after the GPU part is done (on gpu5 or on the Mac; see prep_davis_mac_gpu.sh):
# fetch its results if gpu5 made them, UniRig and fTetWild here (gpu5 has neither), then on gpu5 with no GPU
# (CUDA_VISIBLE_DEVICES empty) the reference render (CPU rasterizer) and the texture bake; their outputs come back.
# Run it under scripts/mac_polite_run.py --mode cpu, which pauses it while another experiment's timing probe runs.
#   python3 -I scripts/mac_polite_run.py --mode cpu --log outputs/davis_mac_cpu_polite.log -- \
#       zsh scripts/real/prep_davis_mac_cpu.sh cows bear rhino          (from the repo root)
set -e
H=${ANIMAMIMIC_HOST:?set ANIMAMIMIC_HOST}; R=${ANIMAMIMIC_REMOTE_ROOT:?set ANIMAMIMIC_REMOTE_ROOT}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 $H)
RS=(rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20")
for a in "$@"; do
  seq=data/davis_$a; name=davis_$a; C=$R/seqs/$name.claim; S=$R/seqs/$name; log=outputs/${name}_prep.log
  until $SSH "[ -f $C/done ]" 2>/dev/null; do sleep 180; done
  if [ "$($SSH "cat $C/owner")" = gpu5 ] && [ ! -f $seq/.done_fetch ]; then
    $RS $H:$S/{shape.obj,input.glb,camera.json,fit_frame0.json,fit_frame0.png,frame0.png,frame0_mask.png,frames,masks,tracks.npz,depth.npz} $seq/
    for s in shape fit alltracker vggt; do $RS $H:$S.$s.log outputs/${name}_$s.log 2>/dev/null || true; done
    touch $seq/.done_fetch
    echo "$(date +%T) $a fetched the GPU part from gpu5: $(grep -o '"iou": [0-9.]*' $seq/fit_frame0.json)" | tee -a $log
  fi
  .venv/bin/python -c "
from PIL import Image; import numpy as np
m = Image.open('$seq/frame0_mask.png').convert('L').resize((512, 512), Image.BILINEAR)
Image.fromarray(((np.asarray(m) > 127) * 255).astype(np.uint8)).save('$seq/reference_mask.png')"
  if [ ! -f $seq/.done_unirig ]; then
    bash scripts/prep_00_unirig_mac.sh third_party/UniRig third_party/venvs/unirig $seq/input.glb $seq > outputs/${name}_unirig.log 2>&1
    touch $seq/.done_unirig
    echo "$(date +%T) $a UniRig: $(tail -1 outputs/${name}_unirig.log | cut -c1-150)" | tee -a $log
  fi
  if [ ! -f $seq/.done_tet ]; then
    .venv/bin/python scripts/prep_07_tetmesh.py --seq $seq > outputs/${name}_tet.log 2>&1
    touch $seq/.done_tet
    echo "$(date +%T) $a tet: $(tail -1 outputs/${name}_tet.log | cut -c1-150)" | tee -a $log
  fi
  $RS $seq/{rigged.glb,input_baked.glb,tet.npz,reference_mask.png} $H:$S/
  $SSH "cd $R/code && export CUDA_VISIBLE_DEVICES= MPLCONFIGDIR=$R/tmp_davisprep/mpl && source $R/venv/bin/activate && \
    nice -n 10 python scripts/prep_01_render_view.py --seq $S --keep_camera --device cpu --backend raster > $S.render.log 2>&1 && \
    nice -n 10 python scripts/bake_texture.py --seq $S > $S.bake.log 2>&1; echo exit \$?; tail -1 $S.render.log; tail -1 $S.bake.log" | tee -a $log
  $RS $H:$S/{reference.png,texture_baked.png,texture_baked.npz,texture_baked.json,textured_rest.glb,texture_baked_check.png} $seq/
  echo "$(date +%T) $a CPU part done (UniRig, tet, reference render, texture)" | tee -a $log
done

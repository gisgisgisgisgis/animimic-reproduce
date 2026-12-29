#!/usr/bin/env bash
# DAVIS S1+ARAP with a TRELLIS.2 shape conditioned on EVERY frame of the clip at once: the DINOv3 tokens of all 32
# frames are concatenated into one condition (no averaging). Otherwise exactly step_t2.sh.
#   bash scripts/davis/step_t2.sh <step> <animal> [seed]
# steps: seq dinov3 shape fit unirig frames cowtracker vggt tet bake stage1 arap stage2
set -euo pipefail
cd "$(dirname "$0")/../.."
step=$1; a=$2; seed=${3:-0}
TP=${ANIMAMIMIC_TP:-/home/kai1115/code/animimic-tp}
PY=$TP/venvs/main/bin/python; PYT=$TP/venvs/trellis2/bin/python
SRC=data/davis_$a; S=data/davis_t2mfc_$a; O=outputs/davis/runs_t2mfc/$a/seed$seed
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export CUDA_HOME=/usr/local/cuda-12.4 PATH=/usr/local/cuda-12.4/bin:$PATH
COMMON=(--seq $S --device cuda --backend raster --image_size 384 --sigma 1e-5 --batch_frames 4 --depth_norm per_frame --skin_smooth 30)
FPS=$(python3 -c "import json;print(json.load(open('$SRC/davis_crop.json'))['fps'])")
t0=$(date +%s.%N)
case $step in
  seq)   # same DAVIS clip, crop and masks as the Hunyuan3D-2 run
         mkdir -p $S && cp -r $SRC/rgba $SRC/input_video.mp4 $SRC/frame0.png $SRC/frame0_mask.png $SRC/davis_crop.json $S/
         $PY -c "
from PIL import Image; import numpy as np
rgb = np.asarray(Image.open('$S/frame0.png').convert('RGB')); m = np.asarray(Image.open('$S/frame0_mask.png').convert('L'))
Image.fromarray(np.dstack([rgb, m]), 'RGBA').save('$S/frame0_rgba.png')" ;;
  dinov3) # gated on Hugging Face (manual review): retry until the user is logged in (hf auth login) AND approved
         until $PYT -c "from huggingface_hub import snapshot_download; print(snapshot_download('facebook/dinov3-vitl16-pretrain-lvd1689m'))" 2>/dev/null; do
           echo "$(date +%T) DINOv3 not downloadable yet (not logged in, or access still under review); retrying in 5 min"
           sleep 300
         done ;;
  shape) mkdir -p $TP/weights
         for r in microsoft/TRELLIS.2-4B microsoft/TRELLIS-image-large facebook/dinov3-vitl16-pretrain-lvd1689m; do
           d=$($PYT -c "from huggingface_hub import snapshot_download; print(snapshot_download('$r', local_files_only=True))")
           n=${r#*/}; [ "$n" = dinov3-vitl16-pretrain-lvd1689m ] && n=dinov3-vitl16
           ln -sfn $d $TP/weights/$n
         done
         ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers $PYT scripts/remote/trellis2_frame0_shape.py --code $TP/TRELLIS.2 \
           --weights $TP/weights --image $S/frame0_rgba.png --extra_images $(ls $S/rgba/*.png | tail -n +2) --multi_mode concat --out $S/shape_trellis2_raw.obj --seed 0
         $PY scripts/real/watertight_from_voxels.py --mesh $S/shape_trellis2_raw.obj --out $S/shape_trellis2_watertight.obj --res 512 --mode visibility
         $PY scripts/real/trellis2_shape_to_seq.py --raw $S/shape_trellis2_watertight.obj --seq $S --meshlab_python $PY ;;
  fit)   $PY scripts/prep_09b_fit_frame0.py --seq $S --fit_fov --device cuda
         $PY -c "
from PIL import Image; import numpy as np
m = Image.open('$S/frame0_mask.png').convert('L').resize((512, 512), Image.BILINEAR)
Image.fromarray(((np.asarray(m) > 127) * 255).astype(np.uint8)).save('$S/reference_mask.png')" ;;
  unirig) PATH=$TP/venvs/unirig/bin:$PATH bash scripts/prep_00_unirig.sh $TP/UniRig $S/input.glb $S
          [ -s $S/rigged.glb ] || { echo "UniRig wrote no rigged.glb (its launch scripts hide errors, e.g. CUDA OOM)"; exit 1; } ;;
  frames) $PY scripts/prep_01_render_view.py --seq $S --keep_camera
          $PY scripts/prep_02_import_video.py --seq $S --video $S/input_video.mp4
          $PY -c "
import json; from pathlib import Path; from PIL import Image; import numpy as np
seq = Path('$S'); size = json.load(open(seq / 'camera.json'))['image_size']; (seq / 'masks').mkdir(exist_ok=True)
for i, p in enumerate(sorted((seq / 'rgba').glob('*.png'))):
    a = Image.open(p).getchannel('A').resize((size, size), Image.BILINEAR)
    Image.fromarray(((np.asarray(a) > 127) * 255).astype(np.uint8)).save(seq / 'masks' / f'{i:05d}.png')
print(f'Wrote {i + 1} masks from the DAVIS annotation')" ;;
  cowtracker) $PY scripts/prep_05_cowtracker.py --seq $S --repo $TP/cowtracker ;;
  vggt)  $PY scripts/prep_06_vggt.py --seq $S --device cuda ;;
  tet)   $PY scripts/prep_07_tetmesh.py --seq $S ;;
  bake)  $PY scripts/bake_texture.py --seq $S ;;
  stage1) mkdir -p $O
          $PY scripts/run_animamimic.py "${COMMON[@]}" --out $O --seed $seed --w_rigid 10 --iters 3000 \
            --trans_max 0.01 --w_reg 1000 ;;
  arap)  $PY scripts/arap_refine.py --seq $S --result $O/stage1.npz --out $O/stage1_arap.npz --lam 0.01 ;;
  stage2) $PY scripts/run_animamimic.py "${COMMON[@]}" --out $O/fem --seed $seed --stage1_from $O/stage1.npz \
            --stage2 --stage2_iters 10 10 --fps $FPS ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
t1=$(date +%s.%N)
mkdir -p outputs/davis/timing_t2mfc
python3 -c "print(f'{\"$step\"} {\"$a\"} seed$seed {$t1-$t0:.1f}')" | tee -a outputs/davis/timing_t2mfc/$a.txt

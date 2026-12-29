#!/usr/bin/env bash
# One step of the DAVIS S1+ARAP vs S1+FEM experiment, for one animal. Run from lida/ (gpu_queue.py sets the GPU).
#   bash scripts/davis/step.sh <step> <animal> [seed]
# steps: prep shape fit unirig frames alltracker vggt tet stage1 arap stage2 bake
set -euo pipefail
cd "$(dirname "$0")/../.."
step=$1; a=$2; seed=${3:-0}
DAVIS=${DAVIS_ROOT:-/home/kai1115/code/davis/DAVIS}
S=data/davis_$a; O=outputs/davis/runs/$a/seed$seed
TP=${ANIMAMIMIC_TP:-/home/kai1115/code/animimic-tp}  # tools + venvs on /home (third_party/ links to a NAS that is out of quota)
PY=$TP/venvs/main/bin/python; PYU=$TP/venvs/unirig/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export CUDA_HOME=/usr/local/cuda-12.4 PATH=/usr/local/cuda-12.4/bin:$PATH
# The exact settings of scripts/remote/run_stage1.sh / run_stage2.sh (the ones the paper-video and camel results used).
COMMON=(--seq $S --device cuda --backend raster --image_size 384 --sigma 1e-5 --batch_frames 4 --depth_norm per_frame --skin_smooth 30)
FPS=$(python3 -c "import json;print(json.load(open('$S/davis_crop.json'))['fps'])" 2>/dev/null || echo 12)
t0=$(date +%s.%N)
case $step in
  prep)  $PY scripts/davis/prep_davis.py --davis $DAVIS --name $a --seq $S ;;
  shape) $PY scripts/prep_09a_frame0_to_3d.py --video $S/input_video.mp4 --mask $S/frame0_mask.png --seq $S \
           --repo $TP/Hunyuan3D-2 --model tencent/Hunyuan3D-2 --subfolder hunyuan3d-dit-v2-0 \
           --octree_resolution 512 --faces 60000 --device cuda ;;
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
  alltracker) $PY scripts/prep_05_alltracker.py --seq $S --repo $TP/alltracker --device cuda ;;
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
mkdir -p outputs/davis/timing
python3 -c "print(f'{\"$step\"} {\"$a\"} seed$seed {$t1-$t0:.1f}')" | tee -a outputs/davis/timing/$a.txt

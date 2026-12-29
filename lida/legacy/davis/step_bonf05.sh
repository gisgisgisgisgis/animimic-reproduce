#!/usr/bin/env bash
# Same as step_bon.sh for a hand-picked candidate (pick_f05.json: elephant frame 5, whose trunk is complete; the
# automatic pick, frame 0, has a stub trunk because the scores do not check it). Separate data and output folders.
# DAVIS S1+ARAP from the best of N single-frame TRELLIS.2 meshes (scripts/davis/best_of_n.py: every frame x 2 seeds).
# The picked mesh shows frame k of the clip, so the camera fit and the texture use frame k and the tracks start there.
# Otherwise exactly step_t2.sh.
#   bash scripts/davis/step_bon.sh gen|clean <animal> <TRELLIS.2 seed>
#   bash scripts/davis/step_bon.sh score|seq|fit|unirig|frames|cowtracker|vggt|tet|bake <animal>
#   bash scripts/davis/step_bon.sh stage1|arap <animal> <seed>
set -euo pipefail
cd "$(dirname "$0")/../.."
step=$1; a=$2; seed=${3:-0}
TP=${ANIMAMIMIC_TP:-/home/kai1115/code/animimic-tp}
PY=$TP/venvs/main/bin/python; PYT=$TP/venvs/trellis2/bin/python
SRC=data/davis_$a; S=data/davis_bonf05_$a; O=outputs/davis/runs_bonf05/$a/seed$seed
B=outputs/davis/best_of_n/$a
pick() { python3 -c "import json;print(json.load(open('$B/pick_f05.json'))['$1'])"; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export CUDA_HOME=/usr/local/cuda-12.4 PATH=/usr/local/cuda-12.4/bin:$PATH
COMMON=(--seq $S --device cuda --backend raster --image_size 384 --sigma 1e-5 --batch_frames 4 --depth_norm per_frame --skin_smooth 30)
FPS=$(python3 -c "import json;print(json.load(open('$SRC/davis_crop.json'))['fps'])")
t0=$(date +%s.%N)
case $step in
  gen)   $PY scripts/davis/best_of_n.py list $a $seed
         ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers $PYT scripts/remote/trellis2_frame0_shape.py --code $TP/TRELLIS.2 \
           --weights $TP/weights --batch $B/batch_s$seed.json ;;
  clean) $PY scripts/davis/best_of_n.py clean $a $seed ;;
  score) $PY scripts/davis/best_of_n.py score $a ;;
  seq)   k=$(pick frame); mkdir -p $S
         cp -r $SRC/rgba $SRC/input_video.mp4 $SRC/davis_crop.json $S/
         cp $B/pick_f05.json $S/pick.json; cp $B/$(pick name)/shape.obj $S/
         $PY -c "
from PIL import Image
im = Image.open('$B/input/$(printf %05d $k).png'); im.save('$S/frame0_rgba.png')
im.convert('RGB').save('$S/frame0.png'); im.getchannel('A').save('$S/frame0_mask.png')" ;;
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
  cowtracker) $PY scripts/prep_05_cowtracker.py --seq $S --repo $TP/cowtracker --ref $(pick frame) ;;
  vggt)  $PY scripts/prep_06_vggt.py --seq $S --device cuda ;;
  tet)   $PY scripts/prep_07_tetmesh.py --seq $S ;;
  bake)  $PY scripts/bake_texture.py --seq $S ;;
  stage1) mkdir -p $O
          $PY scripts/run_animamimic.py "${COMMON[@]}" --out $O --seed $seed --w_rigid 10 --iters 3000 \
            --trans_max 0.01 --w_reg 1000 ;;
  arap)  $PY scripts/arap_refine.py --seq $S --result $O/stage1.npz --out $O/stage1_arap.npz --lam 0.01 ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
t1=$(date +%s.%N)
mkdir -p outputs/davis/timing_bonf05
python3 -c "print(f'{\"$step\"} {\"$a\"} seed$seed {$t1-$t0:.1f}')" | tee -a outputs/davis/timing_bonf05/$a.txt

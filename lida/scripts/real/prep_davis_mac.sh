#!/bin/zsh
# A DAVIS clip -> a sequence, all on the Mac (no GPU server). Before this: scripts/real/prep_davis.py.
# Frame 0 -> Hunyuan3D-2 full shape (MPS, alpha from DAVIS's mask) -> camera/fov fit -> UniRig -> frames, masks from
# DAVIS's own masks (no SAM2) -> AllTracker -> VGGT -> fTetWild -> baked texture. The UniRig rig is the baseline;
# scripts/real/blender_<animal>_rig_prior.py makes the prior rig from <seq>/input_baked.glb afterwards.
#   zsh scripts/real/prep_davis_mac.sh data/davis_bear          (from the repo root)
# Set SKIP_SHAPE=1 to keep an existing <seq>/shape.obj.
set -e
seq=$1; name=$(basename $seq); log=outputs/${name}_prep.log
mkdir -p outputs; : > $log
if [ -z "$SKIP_SHAPE" ]; then
  HF_HUB_OFFLINE=1 third_party/venvs/hunyuan3d/bin/python scripts/prep_09a_frame0_to_3d.py --video $seq/frame0.png \
    --mask $seq/frame0_mask.png --seq $seq --model tencent/Hunyuan3D-2 --subfolder hunyuan3d-dit-v2-0 \
    --octree_resolution 512 --faces 60000 > outputs/${name}_shape.log 2>&1
  tail -1 outputs/${name}_shape.log | tee -a $log
fi
.venv/bin/python scripts/prep_09b_fit_frame0.py --seq $seq --fit_fov > outputs/${name}_fit.log 2>&1
echo "fit: $(grep -o '"iou": [0-9.]*' $seq/fit_frame0.json) $(grep -o '"fov_deg": [0-9.]*' $seq/fit_frame0.json)" | tee -a $log
.venv/bin/python -c "
from PIL import Image; import numpy as np
m = Image.open('$seq/frame0_mask.png').convert('L').resize((512, 512), Image.BILINEAR)
Image.fromarray(((np.asarray(m) > 127) * 255).astype(np.uint8)).save('$seq/reference_mask.png')"
bash scripts/prep_00_unirig_mac.sh third_party/UniRig third_party/venvs/unirig $seq/input.glb $seq > outputs/${name}_unirig.log 2>&1
.venv/bin/python scripts/prep_01_render_view.py --seq $seq --keep_camera 2>&1 | tail -2 | tee -a $log
n=$(ls $seq/rgba/*.png | wc -l | tr -d ' ')
.venv/bin/python scripts/prep_02_import_video.py --seq $seq --video $seq/input_video.mp4 --num_frames $n | tee -a $log
.venv/bin/python -c "
import json; from pathlib import Path; from PIL import Image; import numpy as np
seq = Path('$seq'); size = json.load(open(seq / 'camera.json'))['image_size']; (seq / 'masks').mkdir(exist_ok=True)
for i, p in enumerate(sorted((seq / 'rgba').glob('*.png'))):
    a = Image.open(p).getchannel('A').resize((size, size), Image.BILINEAR)
    Image.fromarray(((np.asarray(a) > 127) * 255).astype(np.uint8)).save(seq / 'masks' / f'{i:05d}.png')
print(f'Wrote {i + 1} masks from the alpha channel')" | tee -a $log
third_party/venvs/prep/bin/python scripts/prep_05_alltracker.py --seq $seq --repo third_party/alltracker > outputs/${name}_alltracker.log 2>&1
third_party/venvs/prep/bin/python scripts/prep_06_vggt.py --seq $seq > outputs/${name}_vggt.log 2>&1
tail -1 outputs/${name}_alltracker.log outputs/${name}_vggt.log | tee -a $log
.venv/bin/python scripts/prep_07_tetmesh.py --seq $seq 2>&1 | tail -2 | tee -a $log
.venv/bin/python scripts/bake_texture.py --seq $seq > outputs/${name}_bake.log 2>&1
tail -1 outputs/${name}_bake.log | tee -a $log
echo "prep done $seq $(date +%T)" | tee -a $log

#!/bin/zsh
# Real-video test (ActionMesh's DAVIS camel), Mac part. Before this: scripts/real/prep_real_camel.py here, then
# run_camel_shape.sh on the GPU server (Hunyuan3D-2 shape from frame 0 + camera/fov fit).
# This fetches the fit, runs UniRig, imports the 16 frames, writes masks from the clip's own alpha channel
# (ActionMesh ships it already segmented, so SAM2 is skipped), AllTracker, VGGT, fTetWild, and uploads the sequence.
#   zsh scripts/real/run_real_camel_mac.sh       (from the repo root; set ANIMAMIMIC_HOST=user@server and
#   ANIMAMIMIC_REMOTE_ROOT=<workspace folder on the server> first)
set -e
seq=data/real_camel; name=real_camel; log=outputs/${name}_prep.log
H=${ANIMAMIMIC_HOST:?set ANIMAMIMIC_HOST}; R=${ANIMAMIMIC_REMOTE_ROOT:?set ANIMAMIMIC_REMOTE_ROOT}
K=(-o BatchMode=yes -o ConnectTimeout=20)
mkdir -p outputs; : > $log
scp $K -q $H:$R/seqs/$name/{input.glb,camera.json,fit_frame0.json,fit_frame0.png,shape.obj} $seq/
echo "fit: $(grep -o '"iou": [0-9.]*' $seq/fit_frame0.json) $(grep -o '"fov_deg": [0-9.]*' $seq/fit_frame0.json)" | tee -a $log
.venv/bin/python -c "
from PIL import Image; import numpy as np
m = Image.open('$seq/frame0_mask.png').convert('L').resize((512, 512), Image.BILINEAR)
Image.fromarray(((np.asarray(m) > 127) * 255).astype(np.uint8)).save('$seq/reference_mask.png')"
bash scripts/prep_00_unirig_mac.sh third_party/UniRig third_party/venvs/unirig $seq/input.glb $seq > outputs/${name}_unirig.log 2>&1
.venv/bin/python scripts/prep_01_render_view.py --seq $seq --keep_camera 2>&1 | tail -2 | tee -a $log
.venv/bin/python scripts/prep_02_import_video.py --seq $seq --video $seq/input_video.mp4 | tee -a $log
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
rsync -a -e "ssh ${K[*]}" $seq/{camera.json,rigged.glb,tracks.npz,depth.npz,frames,masks,reference_mask.png,input.glb,tet.npz} $H:$R/seqs/$name/
echo "prep done $seq $(date +%T)" | tee -a $log

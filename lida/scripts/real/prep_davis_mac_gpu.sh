#!/bin/zsh
# GPU part of preparing DAVIS clips on the Mac, for when the Mac is free before gpu5. The same steps as gpu5's
# prep_davis_queue.sh: frame 0 -> Hunyuan3D-2 full shape -> camera/fov fit -> frames and masks (DAVIS's own) ->
# AllTracker -> VGGT. Each clip is claimed on gpu5 first (seqs/davis_<name>.claim; mkdir is atomic), so the two
# machines never both prepare it; the results go up to gpu5 and the claim gets a "done" file.
# Run it under scripts/mac_polite_run.py --mode gpu, which stops it while the other experiments on this Mac run and
# starts it again afterwards; each finished step leaves <seq>/.done_<step> and is skipped on the rerun.
#   python3 -I scripts/mac_polite_run.py --mode gpu --log outputs/davis_mac_gpu_polite.log -- \
#       zsh scripts/real/prep_davis_mac_gpu.sh cows bear rhino          (from the repo root)
set -e
H=${ANIMAMIMIC_HOST:?set ANIMAMIMIC_HOST}; R=${ANIMAMIMIC_REMOTE_ROOT:?set ANIMAMIMIC_REMOTE_ROOT}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 $H)
for a in "$@"; do
  seq=data/davis_$a; name=davis_$a; C=$R/seqs/$name.claim; log=outputs/${name}_prep.log
  claim=$($SSH "mkdir $C 2>/dev/null && echo mac > $C/owner; echo \$(cat $C/owner) \$([ -f $C/done ] && echo done)")
  [[ $claim == mac* ]] || { echo "$(date +%T) $a claimed by ${claim}, skipped" | tee -a $log; continue; }
  [[ $claim == *done* ]] && { echo "$(date +%T) $a already done"; continue; }
  step() {  # name, command... ; skipped when <seq>/.done_<name> exists
    local s=$1; shift
    [ -f $seq/.done_$s ] && return 0
    "$@" > outputs/${name}_$s.log 2>&1
    touch $seq/.done_$s
    echo "$(date +%T) $a $s: $(tail -1 outputs/${name}_$s.log | cut -c1-150)" | tee -a $log
  }
  step shape env HF_HUB_OFFLINE=1 third_party/venvs/hunyuan3d/bin/python scripts/prep_09a_frame0_to_3d.py \
    --video $seq/frame0.png --mask $seq/frame0_mask.png --seq $seq --model tencent/Hunyuan3D-2 \
    --subfolder hunyuan3d-dit-v2-0 --octree_resolution 512 --faces 60000
  step fit .venv/bin/python scripts/prep_09b_fit_frame0.py --seq $seq --fit_fov
  n=$(ls $seq/rgba/*.png | wc -l | tr -d ' ')
  step frames .venv/bin/python scripts/prep_02_import_video.py --seq $seq --video $seq/input_video.mp4 --num_frames $n
  step masks .venv/bin/python -c "
import json; from pathlib import Path; from PIL import Image; import numpy as np
seq = Path('$seq'); size = json.load(open(seq / 'camera.json'))['image_size']; (seq / 'masks').mkdir(exist_ok=True)
for i, p in enumerate(sorted((seq / 'rgba').glob('*.png'))):
    a = Image.open(p).getchannel('A').resize((size, size), Image.BILINEAR)
    Image.fromarray(((np.asarray(a) > 127) * 255).astype(np.uint8)).save(seq / 'masks' / f'{i:05d}.png')
print(f'Wrote {i + 1} masks from the alpha channel')"
  step alltracker third_party/venvs/prep/bin/python scripts/prep_05_alltracker.py --seq $seq --repo third_party/alltracker
  step vggt third_party/venvs/prep/bin/python scripts/prep_06_vggt.py --seq $seq
  rsync -a -e "ssh -o BatchMode=yes" $seq/{shape.obj,input.glb,camera.json,fit_frame0.json,fit_frame0.png,frame0.png,frame0_mask.png,frames,masks,tracks.npz,depth.npz} $H:$R/seqs/$name/
  $SSH "touch $C/done"
  echo "$(date +%T) $a GPU part done on the Mac, uploaded" | tee -a $log
done

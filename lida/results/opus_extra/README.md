# Opus 5.5 額外做的：手綁骨架，以及重建 mesh 再綁骨架

這條分支 = `lida/animamimic-reproduce`（原本流程：image-to-3D mesh → UniRig → Stage 1 → ARAP），再加上論文沒有、由 Claude Opus 5.5 另外做的三件事：

1. **手綁先驗骨架**：mesh 不變，骨架改成依動物解剖在 Blender 裡放，並且附上每個關節的活動範圍。
2. **重建 mesh 再綁骨架**：不用 Hunyuan3D-2 或 TRELLIS.2，mesh、骨架、蒙皮從頭一起做，有口腔、舌頭、眼球和可以閉上的眼皮。
3. **多幀貼圖**：貼圖從所有幀烘，不只第 0 幀。

**共同的計分方式**：

- 都在輸入視角量（512 px、烘焙貼圖），經過 ARAP。
- 拉扯 p99 用的是 2026-12-06 修正後的 `tests/surface_distortion.py`（見主 README 第 12 節）。
- ↑ 越高越好，↓ 越低越好。
- 每種設定都只跑一次。

## 1. 手綁先驗骨架（prior rig）

**做法**

- 骨架在 Blender 裡依解剖放，見 `scripts/real/prior_rig.py` 和各動物的 `scripts/real/blender_<動物>_rig_prior.py`。
- 關節依動物而定：
  - 下顎、上下唇。
  - 耳朵（每隻 1–3 節）。
  - 脖子多節、尾巴多節。
  - 牛有頸鈴，犀牛有上唇。
- 嘴沿嘴線切開。和 UniRig 版相比，頂點、面和順序都一樣，只有嘴線上的頂點移動，最多約 0.006（mesh 大小為 1）。
- 每個關節的活動範圍寫在 `joint_limits.json`。Stage 1 加 `--joint_limits`（`animamimic/limits.py`）：每次更新後，把關節旋轉投影回範圍內，鉸鏈關節只能沿鉸鏈軸轉，偏軸有上限。
- 其他設定和 UniRig 版完全相同：mesh、貼圖、相機、追蹤點、深度、Stage 1 參數都一樣。

**分數**

| 影片 | mesh | 骨架 | SSIM ↑ | LPIPS AlexNet ↓ | LPIPS VGG ↓ | IoU ↑ | 拉扯 p99 ↓ | 抖動 ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 駱駝（DAVIS） | TRELLIS.2 | 先驗 49 | 0.895 | 0.089 | 0.085 | 0.907 | 10.3% | 0.46% |
| | | Blender 手綁 39（無範圍） | **0.897** | 0.089 | **0.084** | **0.909** | 10.3% | 0.45% |
| | | UniRig 93 → 43 | 0.893 | 0.092 | 0.087 | 0.902 | 10.4% | 0.42% |
| 小狗（論文影片 4） | Hunyuan3D-2 | 先驗 44 | **0.922** | **0.079** | **0.081** | **0.839** | 9.7% | 3.15% |
| | | UniRig 43 | 0.920 | 0.083 | 0.084 | 0.829 | 9.6% | 3.08% |
| 白狼（論文影片 5） | Hunyuan3D-2 | 先驗 39 | **0.910** | 0.080 | **0.093** | 0.913 | 6.2% | **0.68%** |
| | | UniRig 32 | 0.909 | 0.080 | 0.094 | 0.913 | 6.2% | 0.79% |
| 小貓（論文影片 2） | Hunyuan3D-2 | 先驗 40 | **0.898** | **0.083** | **0.085** | **0.902** | 9.1% | 1.11% |
| | | UniRig 23 | 0.893 | 0.088 | 0.088 | 0.893 | 8.7% | 1.09% |
| 牛（DAVIS） | Hunyuan3D-2 | 先驗 37 | **0.903** | 0.105 | 0.089 | 0.818 | 11.6% | **1.00%** |
| | | UniRig 35 | 0.902 | **0.101** | **0.087** | **0.820** | 11.3% | 1.03% |
| 熊（DAVIS） | Hunyuan3D-2 | 先驗 34 | **0.817** | **0.135** | **0.134** | **0.869** | 12.7% | 1.01% |
| | | UniRig 34 | 0.810 | 0.148 | 0.143 | 0.836 | 11.8% | 1.01% |
| 犀牛（DAVIS） | Hunyuan3D-2 | 先驗 35 | **0.851** | **0.116** | **0.113** | **0.893** | 10.1% | 0.58% |
| | | UniRig 34 | 0.846 | 0.121 | 0.117 | 0.878 | 9.5% | 0.60% |

**看到的現象**

- **影像分數**：
  - 小貓、熊、犀牛是先驗骨架較好，IoU 分別高 0.009、0.033、0.015。
  - 小狗略好。
  - 白狼、牛打平。
  - 小貓 UniRig 版的左耳有 544 個頂點主要跟著脖子，頭一轉耳朵就被拉寬；先驗骨架每隻耳朵有自己的關節，掛在頭上。
- **腿側歪**（`tests/leg_tilt.py`）：先驗骨架約少一半。
  - 駱駝：2.8%，Blender 39 是 5.3%，UniRig 是 5.5%。
  - 牛：3.2%，UniRig 是 6.0%。
- **嘴都沒張開**：小狗、白狼的影片裡有張嘴，但落在下顎的追蹤點幾乎跟著頭動，輪廓也看不到下巴，所以 Stage 1 沒有張嘴的訊號。這些 mesh 本身也沒有口腔。
- **常頂到範圍上限**：約 14% 的（幀，關節）停在範圍邊界上，主要是腿遠端鉸鏈的「偏離鉸鏈平面最多 5°」。擬合想讓小腿往側面彎，被範圍擋住。
- **駱駝 Stage 2**（三種骨架都跑了）：
  - Stage 2 + ARAP 之後，三者的 IoU 都是 0.901–0.902，骨架之間的差距被抹平。
  - 側歪不變（2.9／5.3／5.5%），所以活動範圍的效果在 Stage 2 之後還在。
  - 輸入視角分數都比 Stage 1 + ARAP 略低。

**檔案**

| 檔案 | 內容 |
| --- | --- |
| `cows_prior_vs_unirig.mp4`、`bear_prior_vs_unirig.mp4`、`rhino_prior_vs_unirig.mp4` | DAVIS 三隻：先驗骨架和 UniRig 並排，三列依序是輸入視角、+90°、−45° |
| `camel_prior_vs_blender.mp4` | 駱駝：先驗 49 和 Blender 手綁 39 並排 |
| `camel_prior_demo.mp4`、`camel_prior_demo.png` | 駱駝先驗骨架手動擺姿勢（不經擬合）：嚼、打哈欠、轉耳朵、張望、甩尾巴、駝峰晃、同側步（`scripts/real/blender_camel_demo.py`、`tests/prior_demo_video.py`） |

論文影片（小狗、白狼、小貓）的結果影片和圖片含有論文影片的畫面，不放進 repo。

## 2. 重建 mesh 再綁骨架（小狗、牛）

**做法**（`scripts/selfmesh/`）

- **配方**：`species_self.py` 寫每種動物的解剖比例和臉部配方：
  - 唇縫。
  - 口腔，和掛在下顎上的舌頭。
  - 眼窩裡的眼球。
  - 帶眼裂的眼皮殼。
  - 上下眼皮各一個關節：lidUL、lidDL、lidUR、lidDR。
  - 牛多一個頸鈴關節。
  - `pa/` 是參數化的 SDF 四足動物。
- **建網格**（`selfmesh.py`）：
  - SDF 用 surface nets 取 1.1 mm 的網格，簡化到約 7 萬面。
  - 每個頂點標上部位：皮、口腔、舌頭、眼球、虹膜、瞳孔、眼皮內側、鼻子、唇。
  - 蒙皮權重和 mesh 一起算，嘴線和眼皮有專門的規則。
- **對齊第 0 幀**（`fit_selfmesh.py`）：
  - 可微 SDF 光線算繪，對第 0 幀的輪廓、VGGT 深度、手點的關鍵點（`keypoints/*.json`）擬合，加上站姿先驗。
  - Mac CPU 約 4.5 分鐘。結果在 `fits/`。
  - 第 0 幀輪廓 IoU：小狗 0.912（Hunyuan3D-2 是 0.846），牛 0.922（Hunyuan3D-2 是 0.847）。
- **建成序列**（`make_seq.sh`）：
  - `build_fitted.py` 把 mesh 放進影片的座標系。
  - `blender_selfmesh.py` 輸出 `rigged.glb`。
  - 從第 0 幀烘貼圖。
  - `recolor_selfmesh.py` 上色：
    - 左右鏡像補看不到的那一側：頭部對兩眼中間的平面鏡射，其他部位對身體中線。
    - 依部位上色：口腔、舌頭、虹膜逐像素畫，眼皮邊和唇線用漸層混色。
  - 再輸出一次帶貼圖的 `rigged.glb`。
  - `make_limits.py` 產生 `joint_limits.json`。
- **Stage 1**：和其他動物相同，另加 `--joint_limits`，以及 `--rigid_free jaw,lidUL,lidDL,lidUR,lidDR`（牛再加 `bell`）。這些小關節的皮本來就要拉伸，所以不算進剛性項。

**小狗**（對照論文自己的結果影片 `ours_4.mp4`）：

| | SSIM ↑ | LPIPS AlexNet ↓ | LPIPS VGG ↓ | IoU ↑ | 拉扯 p99 ↓ | 抖動 ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| Hunyuan3D-2 + 先驗 44 | **0.922** | **0.079** | **0.081** | 0.839 | 9.7% | 3.15% |
| Hunyuan3D-2 + UniRig 43 | 0.920 | 0.083 | 0.084 | 0.829 | 9.6% | 3.08% |
| 重建 v1 | 0.918 | 0.086 | 0.085 | **0.869** | **8.7%** | **2.49%** |
| 重建 v3（眼睛位置、眼皮、虹膜、唇線修過） | 0.919 | 0.088 | 0.086 | 0.867 | 8.9% | 2.86% |
| 重建 v3 + 下顎框 rgb 損失 | 0.912 | 0.091 | 0.089 | 0.852 | 8.9% | 3.18% |
| 重建 v4（眼睛朝前 + 鏡像補色） | 0.919 | 0.087 | 0.085 | 0.868 | 9.0% | 2.83% |

**牛**（DAVIS，對影片本身）：

| | SSIM ↑ | LPIPS AlexNet ↓ | LPIPS VGG ↓ | IoU ↑ | 拉扯 p99 ↓ | 抖動 ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| Hunyuan3D-2 + 先驗 37 | **0.903** | 0.105 | 0.089 | 0.818 | 11.6% | **1.00%** |
| Hunyuan3D-2 + UniRig 35 | 0.902 | 0.101 | **0.087** | **0.820** | 11.3% | 1.03% |
| 重建 | 0.900 | **0.095** | 0.088 | 0.818 | **11.2%** | 1.01% |

**看到的現象**

- **整體**：
  - 小狗：重建 mesh 的 IoU 最高（高約 0.03），拉扯和抖動最低；SSIM/LPIPS 略差，差在臉的正面看起來不像。
  - 牛：重建版 LPIPS AlexNet 最好，其餘打平。
- **眼皮會閉**：
  - 小狗：影片第 9 幀附近瞇眼，v3/v4 的上眼皮在那段闔上。但 v4 的左上眼皮在其他幾段也闔到 33–40°，那幾幀影片裡眼睛是張開的，眼皮常在範圍上下限之間跳。
  - 牛：左上眼皮在第 9–13 幀闔 17–24°。遠側的眼睛看不到，完全沒動。
- **下顎沒張開**：
  - AllTracker 落在下顎的追蹤點，在張嘴的幀相對頭部幾乎不動（< 1 px），所以 Stage 1 沒有張嘴的訊號。
  - 拿掉剛性項沒用。
  - 加只看下顎框內顏色的 rgb 損失（`--part_rgb jaw --w_part_rgb 2`），分數反而變差。
  - 掃下顎角度（`diag/jaw_sweep.py`）：連下顎框內的損失都在 0–5° 最低，因為影片裡的小狗大多只是微笑。
- **頭轉得比先驗骨架少**（`diag/head_rot.py`）：
  - 小狗第 8–11 幀約 15°，先驗骨架約 33°。
  - 牛的先驗骨架往兩邊共擺 34°，重建版只從 7° 慢慢變到 17°。
  - 掃頭部轉角（`diag/head_yaw_sweep.py`）：總損失最低點就在現在的位置，最佳化沒有卡住。各項損失不一致：追蹤點偏好現在的角度，剪影和顏色偏好往一邊轉，深度偏好往另一邊。
- **還不像的地方**：
  - 小狗：眼睛有一圈淺色眼白（影片裡整片深色）；耳朵直直往外伸（影片裡是垂軟的）。
  - 牛：臉頰到下顎有一圈淺色接縫；頸鈴比影片大、掛得比較前面。

**檔案**

| 檔案 | 內容 |
| --- | --- |
| `cow_selfmesh_pose_check.png` | 重建的牛：靜止、張嘴、閉眼，從三個角度看 |
| `cow_selfmesh_vs_prior.mp4` | 牛：先驗骨架（Hunyuan3D-2 mesh）和重建 mesh 並排 |
| `cow_selfmesh_heads.png` | 牛的頭部特寫，挑 6 幀：影片、先驗、UniRig、重建 |

小狗的貼圖是從論文影片烘出來的，所以小狗的圖和影片不放進 repo。

## 3. 多幀貼圖（`scripts/bake_multiframe.py`）

**做法**

- `bake_texture.py` 只用第 0 幀，第 0 幀看不到或斜著看到的地方，會變成斑塊或鏡像。
- 這裡用 Stage 1 每一幀的姿勢擺好 mesh，把每個貼圖點投影到每一幀。用和 `bake_texture.py` 一樣的判斷：在 z-buffer 最前面、面向鏡頭、離輪廓和遮擋邊緣夠遠。
- 權重是 ((cos − 0.2)/0.8)^8，第 0 幀再 ×20。
- 第 0 幀直接沿用舊貼圖的顏色：`frame0.png` 是原始解析度（小狗 1440 px、牛 640 px），`frames/` 只有 512 px，從 512 px 重取會變糊。
- 沒有任何一幀看到的點，保留舊貼圖。
- 重建 mesh 版經由 `recolor_selfmesh.py --result <stage1.npz>`：在鏡像補色之後、部位上色之前做。

**公平比較**：因為貼圖用到了評分的那些幀，三種 mesh 都用同一組設定重烘，只和重烘過的比。重新評分用 `scripts/selfmesh/rescore_texture.sh`。

| 多幀貼圖前 → 後 | SSIM ↑ | LPIPS AlexNet ↓ | LPIPS VGG ↓ |
| --- | --- | --- | --- |
| 小狗，Hunyuan3D-2 + 先驗 44 | 0.922 → 0.925 | 0.079 → 0.081 | 0.081 → 0.083 |
| 小狗，Hunyuan3D-2 + UniRig 43 | 0.920 → 0.923 | 0.083 → 0.085 | 0.084 → 0.085 |
| 小狗，重建 v4 | 0.919 → 0.922 | 0.087 → 0.089 | 0.085 → 0.086 |
| 牛，Hunyuan3D-2 + 先驗 37 | 0.903 → 0.907 | 0.105 → 0.106 | 0.089 → 0.089 |
| 牛，Hunyuan3D-2 + UniRig 35 | 0.902 → 0.906 | 0.101 → 0.102 | 0.087 → 0.088 |
| 牛，重建 | 0.900 → 0.905 | 0.095 → 0.097 | 0.088 → 0.088 |

- **影像分數**：每種 mesh 的變化方向和大小都一樣，SSIM 升約 0.003–0.005，LPIPS 差 0.001–0.002，排名沒變。原因是各幀和 mesh 沒完全對齊，又只有 512 px，平均起來會糊。
- **覆蓋率**：至少一幀看得到的貼圖，小狗從 22% 升到 34%，牛從 27% 升到 33%（牛幾乎都側身）。
- **外觀上對重建的小狗幫助最大**：臉上的灰色斑塊幾乎消失。
- **另外試過的兩組設定**：
  - 次方 4、第 0 幀 ×2：較糊，牛重建版 LPIPS AlexNet 0.101。
  - 第 0 幀改從 `frames/` 重取：和上表差不多。

**檔案**

| 檔案 | 內容 |
| --- | --- |
| `cow_selfmesh_multiframe_vs_prior.mp4` | 牛，多幀貼圖：先驗骨架和重建 mesh 並排 |
| `cow_multiframe_heads.png` | 牛的頭部特寫：先驗、先驗多幀、重建、重建多幀 |

## 4. 怎麼重跑

**重建 mesh**（Mac CPU）：

```bash
# 對齊第 0 幀（結果已在 scripts/selfmesh/fits/，可以跳過）
.venv/bin/python scripts/selfmesh/fit_selfmesh.py --species puppy --seq data/paper_dog_h2_fov \
    --keypoints scripts/selfmesh/keypoints/paper_dog_h2_fov.json --out outputs/selfmesh/puppy_fit_v3 --iters 600 --rays 3000 --standing
.venv/bin/python scripts/selfmesh/fit_selfmesh.py --species cow --seq data/davis_cows \
    --keypoints scripts/selfmesh/keypoints/davis_cows.json --out outputs/selfmesh/cow_fit --iters 600 --rays 3000 \
    --planted ftoeR,htoeR,htoeL --upright fR,hR --init_depth 0.003 --keep_width 10
# 建序列：mesh、骨架、蒙皮、貼圖、部位上色、關節範圍
zsh scripts/selfmesh/make_seq.sh puppy scripts/selfmesh/fits/puppy_fit_v3.json data/paper_dog_h2_fov data/paper_dog_selfmesh_v4 outputs/selfmesh/puppy_v4
VOXEL=0.001 zsh scripts/selfmesh/make_seq.sh cow scripts/selfmesh/fits/cow_fit.json data/davis_cows data/davis_cows_selfmesh_m outputs/selfmesh/cow_m
```

**Stage 1**（CUDA，每支約 65 分鐘）：

```bash
python scripts/run_animamimic.py --seq data/davis_cows_selfmesh_m --out outputs/davis_cows_selfmesh_m --device cuda \
    --backend raster --image_size 384 --sigma 1e-5 --w_rigid 10 --batch_frames 4 --depth_norm per_frame \
    --trans_max 0.01 --w_reg 1000 --skin_smooth 30 --iters 3000 \
    --joint_limits data/davis_cows_selfmesh_m/joint_limits.json --rigid_free jaw,lidUL,lidDL,lidUR,lidDR,bell
```

**多幀貼圖**：先把序列資料夾複製一份當「新序列」，`texture_baked*`、`camera.json`、`joint_limits.json` 要真的複製，其他可以用連結。重烘只改新序列的貼圖，原本的序列不動。

```bash
# 重建 mesh：在原本的上色流程中間加一步
.venv/bin/python scripts/selfmesh/recolor_selfmesh.py --seq <新序列> --npz outputs/selfmesh/cow_m_fitted.npz --species cow \
    --result outputs/davis_cows_selfmesh_m/stage1_arap.npz --mf_power 8 --mf_f0_bonus 20
# 其他 mesh：直接改 texture_baked.png
.venv/bin/python scripts/bake_multiframe.py --seq <新序列> --result outputs/davis_cows_prior/stage1_arap.npz \
    --out <新序列>/texture_baked.png --power 8 --f0_bonus 20
PAPER=data/davis_cows/input_video.mp4 zsh scripts/selfmesh/rescore_texture.sh davis_cows_prior <新序列> <新名稱>
```

**診斷工具**（`scripts/selfmesh/diag/`）：

| 工具 | 用途 |
| --- | --- |
| `joint_angles.py` | 每幀關節角度 |
| `head_rot.py` | 頭部在鏡頭座標下的轉角 |
| `jaw_sweep.py`、`head_yaw_sweep.py` | 把下顎或頭額外轉一個角度，看各項損失怎麼變 |
| `jaw_sheet.py`、`yaw_sheet.py` | 同上，畫成圖 |
| `head_closeups.py` | 頭部特寫圖；真實影片加 `NOPAPER=1` |
| `stack_two.py` | 兩個結果並排的影片 |
| `strain_owner.py` | 拉扯最大的邊屬於哪個關節 |

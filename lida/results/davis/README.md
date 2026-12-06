# 真實影片：DAVIS 2017 的牛、熊、犀牛（原本流程，2026-12-05～06）

流程和駱駝相同：第 0 幀 → Hunyuan3D-2 全模型 → 相機／FOV 擬合 → UniRig → 影格和 DAVIS 自己的遮罩 → AllTracker（4000 點）→ VGGT → Stage 1 → ARAP。

## 分數

在輸入視角量（512 px、烘焙貼圖），對影片本身計分，都經過 ARAP。

| 動物 | 幀數 | UniRig 關節 | SSIM ↑ | LPIPS AlexNet ↓ | LPIPS VGG ↓ | 輪廓 IoU ↑ | 拉扯 p99 ↓ | 抖動 ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 牛 `cows` | 24 | 35 | 0.902 | 0.101 | 0.087 | 0.820 | 11.3% | 1.03% |
| 熊 `bear` | 24 | 34 | 0.810 | 0.148 | 0.143 | 0.836 | 11.8% | 1.01% |
| 犀牛 `rhino` | 18 | 34 | 0.846 | 0.121 | 0.117 | 0.878 | 9.5% | 0.60% |

- **拉扯 p99**：每幀最糟 1% 的邊長變化，對所有幀平均。用的是 2026-12-06 修正後的 `tests/surface_distortion.py`，見主 README 第 12 節「拉扯指標修正」。
- **抖動**：頂點位置的二階差分，以 mesh 大小的 % 表示。
- **熊和犀牛的腿部指標算不出來**：腿在肚子下連在一起，分不開四條腿。
- **牛**：
  - 腿側歪（`tests/leg_tilt.py`）是 6.0%。
  - 前腿在第 0 幀就交錯，所以交叉數沒有意義。
- **限制**：每隻只跑一次。

## 檔案

| 檔案 | 內容 |
| --- | --- |
| `cows_unirig.mp4`、`bear_unirig.mp4`、`rhino_unirig.mp4` | 五欄依序是影片、影片（DAVIS 沒有論文結果，放同一段）、輸入視角、+90°、−45°。播的是 ARAP 後的結果，整段播兩次 |
| `cows_unirig.png`、`bear_unirig.png`、`rhino_unirig.png` | 同上，挑幾幀排成一張圖 |

## 資料怎麼來

- **來源**：DAVIS 2017 trainval 480p。只取整段只有一隻動物、遮罩從不碰到畫面邊緣的片段：
  - `cows`：第 0–69 幀，每 3 幀取 1，共 24 幀。
  - `bear`：同上，24 幀。
  - `rhino`：第 0–34 幀，每 2 幀取 1，共 18 幀。第 37 幀起頭被樹幹擋住，所以不用。
- **沒用的片段**：
  - 大象大多是背面、看不到頭，遮罩又分成好幾塊。
  - `dog`、`libby`、`dog-agility` 太模糊或太小。
  - `sheep`、`pigs` 有多隻。
  - `horsejump` 有騎士。
- **前處理**：
  - `scripts/real/prep_davis.py`：整段用同一個正方形裁切，白底，DAVIS 遮罩當透明度。
  - `prep_davis_mac.sh`：全部在 Mac 上跑。
  - 也可以把 GPU 和 CPU 兩部分分開跑：`prep_davis_mac_gpu.sh`、`prep_davis_mac_cpu.sh`。
- **第 0 幀相機擬合的輪廓 IoU**：牛 0.847、熊 0.915、犀牛 0.842。
- **Stage 1**（CUDA，每支約 55 分鐘）：

  ```bash
  python scripts/run_animamimic.py --seq data/davis_cows --out outputs/davis_cows_unirig --device cuda --backend raster \
      --image_size 384 --sigma 1e-5 --w_rigid 10 --batch_frames 4 --depth_norm per_frame --trans_max 0.01 \
      --w_reg 1000 --skin_smooth 30 --iters 3000
  ```

- **收尾**（Mac CPU）：`PAPER=data/davis_cows/input_video.mp4 zsh scripts/real/finish_blender_rig.sh davis_cows_unirig:davis_cows`，依序做 ARAP、和影片比較、拉扯、腿部指標、VGG LPIPS。

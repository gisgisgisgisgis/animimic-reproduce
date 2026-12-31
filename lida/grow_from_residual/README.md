# 用影片的誤差長出缺少的關節

UniRig 給的骨架有時候少了關節。例如張嘴的狗，45 個關節裡沒有一個單獨管下顎，影片裡嘴閉起來，模型的嘴還是張著。這裡的程式只看**誤差**（也叫殘差）就把缺的關節長出來：不告訴它哪裡是嘴，也不用事先放好的候選關節。

結果的影片和圖片在 [../results/grow_from_residual/](../results/grow_from_residual/)。所有指令都在 `lida/` 裡執行。

## 做法

誤差 = 同一塊皮膚，骨架放的位置和影片裡的位置差幾個像素（px，512×512 的畫面）。

1. 用現有的骨架追影片，算每個追蹤點的誤差（`resfit.py`）。
2. 圈出**一直**對不上的一塊：至少三成的幀都差 4 px 以上，而且 8 個以上的點沿著表面連在一起（`patches.py`）。只差一兩幀的不算，可能是追蹤抖動。
3. 算這一塊每一幀怎麼轉，找出所有幀共同的轉軸（`grow.py` 的 `rigid_motion`、`hinge`）。
4. 在轉軸上放新關節，挑身體裡、屬於這個部位的點（`place`）。繞著軸上任何一點轉，動作都一樣，所以可以這樣挑。軸沒有經過這個部位時，改挑部位裡最能解釋這個動作的點。
5. 決定帶動哪些皮膚：每個點算「多像跟著它轉」，再沿著表面和穿過身體擴散，相機看不到的那一面也有值（`skin_share`）。
6. 重新擬合。這一塊的誤差要降到一半以下，關節才留下來。還有對不上的就回到第 2 步，最多長 4 個（`loop.py`）。

擬合用快速版的 Stage 1：和 `animamimic/stage1.py` 相同的追蹤、深度、平滑、姿勢、邊長項和權重，但不看顏色和輪廓，在 CPU 上一次大約一分鐘。顏色沒有用到，所以可以拿來核對（`colour_check.py`）。

## 怎麼跑

除了 `env/` 的環境，還要多裝一個套件：

```bash
uv pip install --python .venv/bin/python fast-simplification==0.2.0
```

需要的輸入：

| 輸入 | 內容 | 怎麼來 |
| --- | --- | --- |
| `--seq` | 資料夾，要有 `camera.json`、`depth.npz`、追蹤點 `<名稱>.npz` | 主 README 的前處理（`prep_05_alltracker.py`、`prep_06_vggt.py`、`prep_09b_fit_frame0.py`） |
| `--rig` | UniRig 的 `rigged.glb`（mesh + 骨架） | `prep_00_unirig_mac.sh` |
| `--hand_rig` | 選用。同一個 mesh 的手工骨架，要有 `jaw` 和 `head` 關節 | 只用來報數字和做對照，長關節的時候不會看 |

```bash
S="--seq data/<序列> --rig <UniRig 的 rigged.glb> --tracks tracks --hand_rig <手工骨架.glb> --out outputs/grow/<名稱>"

# 整個流程，沒有 --hand_rig 也能跑
.venv/bin/python grow_from_residual/loop.py $S
# 對照：原本的骨架、長出的關節、放在隨機位置（3 次）、手工的下顎
.venv/bin/python grow_from_residual/compare.py $S
# 核對：算繪出來和影片比顏色
.venv/bin/python grow_from_residual/colour_check.py $S
```

`--out` 裡會有 `loop.json`（每一輪的誤差、關節位置、轉軸）和 `step0.pt`、`step1.pt`……（每一輪的骨架和動作）。用環境變數 `THREADS` 設 CPU 執行緒數，預設 4。

測試影片用 `tests/make_mouth_gt.py` 做，動作是自己寫的，所以每個點真正的位置都知道：

```bash
.venv/bin/python tests/make_mouth_gt.py --src data/<有手工骨架的序列> --dst data/<測試影片> --jaw_deg -24 \
  --nod neck1:8,head:10 --wag tail1:10,tail2:12,tail3:14,tail4:16 --flick ear1_L:30
```

另外兩種追蹤程式：`scripts/prep_05c_cotracker.py`（CoTracker3）、`scripts/prep_05e_vimo.py`（VimoTracker，要 CUDA）。

## 限制

- 只試過一隻狗、一副 UniRig 骨架（seed 12345）。
- 還不能說這隻狗**一定**缺關節：把那塊皮膚交給旁邊一個閒置的舊關節，也修得差不多（測試影片 1.1 px，長新關節 0.6 px）。
- 追蹤程式錯的時候會長出假的關節，流程自己分不出來（見結果頁的尾巴）。
- 長出來的骨架只在快速版擬合上完整比較過；完整的 Stage 1 只核對了第一版 LTX 影片（下顎 13.6 → 2.1 px）。

## 試過但沒有採用

- **關節必須在身體裡，最好的點不在就不長**：擋不住假的尾巴關節。
- **在轉軸上挑離皮膚最近的點**：下顎關節會離手工的轉軸更遠，上吻的誤差也變大。

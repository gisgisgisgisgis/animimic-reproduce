# 怎麼跑實驗（refactor-v2）

一個實驗就是一個設定檔。設定檔列出輸入（哪些影片）、步驟，以及幾個「變體」，每個變體只寫它和別人不一樣的地方。
`scripts/run.py` 會把每個變體套在每個輸入上跑完。同樣設定的步驟只跑一次，變體之間共用；跑過的步驟也不會再跑。

```bash
cd lida
python scripts/run.py configs/exp/camel_rig.yaml -m gpu9 --dry        # 列出會跑什麼、哪些已經有了
python scripts/run.py configs/exp/camel_rig.yaml -m gpu9               # 跑
python scripts/run.py configs/exp/camel_rig.yaml -m gpu9 --variants growcut_original --set stage1.grow_batch=0.2
python scripts/table.py configs/exp/camel_rig.yaml -m gpu9             # 結果表（預設 S1+ARAP）
```

`run.py` 本身只需要有 PyYAML 的 python；每個步驟用機器設定裡的環境執行（`configs/machines/<名稱>.yaml`：venv、repo、資料、工作資料夾）。

## 設定檔

```yaml
base: ../base.yaml                  # 所有步驟的預設值（DAVIS 和駱駝結果用的設定）
name: camel_rig                     # 結果放在 <work>/exp/camel_rig/
inputs:
  camel: {steps: {import: {path: ~/animimic-lida/official-camel/seq}}}   # 輸入可以覆蓋自己的步驟設定
  rhino: {}                         # DAVIS 片段：davis_clip 會用輸入的名字
steps: [import, tet, densify, bake, stage1, arap, eval]
densify: {mode: uniform, metric: inbody, spacing: 0.08}
variants:
  unirig:     {densify.mode: none}                                     # 用點號寫要改的設定
  growcut:    {stage1.merge_by: growcut, stage1.merge_at: 500}
  same_count: {stage1.merge_at: 1500, stage1.merge_to: {ref: growcut/stage1, key: joints_left}}   # 用別的變體的結果
  agent:      {steps: [import, tet, agent_rig, bake, stage1, arap, eval]}                         # 換掉整串步驟
  big:        {extends: growcut, stage1.grow_batch: 0.3}               # 從另一個變體延伸
sweep: {stage1.seed: [0, 1, 2]}     # 每個變體都跑三個 seed
```

- 步驟底下的每個設定都直接變成那個腳本的 `--參數`（`true` 是旗標，`false`／`null` 不傳），所以腳本加了新參數，設定檔就能用，不用改 runner。
- 同一個步驟要在一串裡出現兩次，寫成 `name@tag`（例如 `bake@legfix`），設定是 `name` 的設定再蓋上 `name@tag` 的。
- `{ref: 變體/步驟, key: 欄位}` 會等那個變體的步驟跑完，再從它的 `stage1.json`（或該步驟的結果檔）取值。
- 每個步驟都可以用的設定：`python`（用哪個環境）、`gpu_mib`（要等多少空的 GPU 記憶體）、`skip: true`（跳過）、`env`（額外的環境變數，算進快取）。

## 輸出

- `<work>/steps/<步驟>-<hash>/`：每個不同的步驟一個資料夾。它是上一步資料夾的「視圖」（資料夾是真的，檔案是連結），加上這一步新寫或換掉的檔案，所以每個資料夾都是完整的序列＋結果，舊腳本的 `--seq` 直接指向它就能用。裡面有 `.log`（指令和輸出）和 `.step.json`（設定、hash、git 版本、時間、用哪張 GPU）。
- `<work>/exp/<name>/<輸入>/<變體>` 連到那一串的最後一個資料夾；`<變體>.steps.json` 列出每一步的資料夾。
- hash 由步驟名稱、設定、步驟版本和上一步的 hash 決定。改了腳本的行為，要在 `animamimic/pipeline/steps.py` 把那個步驟的 `version` 加一，或用 `--force <步驟>` 重跑。
- 做完的檔案會設成唯讀：如果某一步透過連結改寫上一步的檔案，會直接報錯，不會默默改壞別的變體的結果。這時要在那一步的 `replaces` 加上那個檔案。
- 一個步驟失敗只會停掉用到它的那幾串；錯誤在那個資料夾的 `.failed` 和 `.log`。修好後重跑同一個指令，只會補跑沒完成的部分。

## 現有的步驟（`animamimic/pipeline/steps.py`）

| 步驟 | 做什麼 | 主要設定 |
| --- | --- | --- |
| `import` | 從現有的序列資料夾開始 | `path` |
| `davis_clip` | DAVIS 2017 片段 → 裁切、白底、標註遮罩 | `num_frames`、`stride`、`start`、`name` |
| `shape` | 第 0 幀 → mesh | `method: hunyuan \| trellis2 \| trellis2_multi` |
| `fit` | 相機擬合、參考遮罩 | `fit_fov` |
| `unirig` | UniRig 骨架＋蒙皮 | |
| `frames` | 參考視角、影片幀、遮罩 | `masks: rgba \| sam2`、`num_frames` |
| `tracks` | 追蹤點 | `method: cowtracker \| alltracker`（預設 cowtracker） |
| `depth` | VGGT 深度 | |
| `tet` | 四面體 | `edge_length_fac` |
| `densify` | 長 rig：加關節，UniRig 重算蒙皮 | `mode: none \| split \| uniform`、`metric: euclid \| geodesic \| inbody`、`spacing`、`attach` |
| `agent_rig` | baseline：Claude 看渲染圖放骨架，UniRig 算蒙皮 | `model`、`effort`、`max_turns` |
| `bake` | 貼圖 | |
| `stage1` | Stage 1（含切／長 rig 的控制器） | `merge_by: none \| motion \| loss \| growcut` 等，見下面 |
| `legfix` | 修正腿：limb_pose → refine_shape --limbs | `occluder`、`refine: {...}` |
| `arap` | ARAP | `lam` |
| `stage2` | FEM | `stage2_iters`、`fps`（預設讀 davis_crop.json） |
| `eval` | 分數和對照影片 → `eval/scores.json` | |

加一個新步驟：在 `steps.py` 寫一個函式，回傳要跑的指令（argv 串列、帶環境變數的 `Cmd`、或吃 `ctx` 的 python 函式），加上 `@step("名稱", gpu_mib=..., replaces=(...))`，就能寫進設定檔的 `steps`。

## 長和切 rig

**長（`densify_skeleton.py`，步驟 `densify`）**：先把長骨頭切段，再在離所有關節都超過 `spacing` 的地方補關節。距離有三種：

- `euclid`：直線距離，原本的做法。兩條腿之間的空隙也算近。
- `geodesic`：沿著表面走的距離。
- `inbody`：在身體裡面走的距離（四面體圖），路徑不會穿出身體。

新關節掛在哪根骨頭下面，由 `attach` 決定：

- `skin`：用 UniRig 蒙皮權重投票，取最近的 8 個表面頂點，用直線距離找。
- `skin_metric`：同樣用權重投票，但最近的 8 個頂點改用 `metric` 的距離找。只有點所在的那個身體部位會投票。用 graph 距離時這是預設。
- `metric`：直接掛在最近的那段骨頭上。

**切和長回來（Stage 1 的控制器，`animamimic/rigctl.py`）**：凍結一個關節，等於把它併進父關節。所以先用加密後的骨架當作所有可能關節的集合，擬合過程中把關節凍結（切）或解凍（長回來）。

- `motion`：在 `merge_at` 一次合併，依表面移動多少決定，合併到剩 `merge_to` 個。
- `loss`：從 `merge_at` 開始分輪。每輪切掉凍結後影片 loss 上升最少的關節，然後微調 `merge_refit` 次迭代。loss 比參考值高出 `merge_eps_total` 時，撤回最後一輪並停止。
- `growcut`：只從 `grow_from` 指定的關節開始：
  - `original` 是加密前 UniRig 的關節，`all` 是全部，`roots` 是只有根。
  - 每輪先切掉影片不需要的關節（同 `loss`），再把影片 loss 梯度最大的凍結關節解凍，所以切掉的關節也能長回來。
  - 停止條件：跑滿 `grow_rounds` 輪、某一輪沒有任何變化、或連續 `grow_patience` 輪 loss 沒有進步 `merge_eps`。

要試新的切法或長法：在 `rigctl.py` 繼承 `RigController`，登記到 `CONTROLLERS`，再把需要的設定加到 `Stage1Config`。

## 測試

```bash
python -m pytest -q tests/            # runner、距離、控制器、核心（CPU，幾分鐘）
```

`tools/` 是分析和畫圖的腳本（原本放在 `tests/`），不是測試。被設定檔取代的舊 `step_*.sh` 在 `legacy/`，那裡的 README 有對照表。

## 看模型和 rig（3D 檢視器）

```bash
# 產生一個可以直接打開、也能傳給別人的 html（模型內嵌，只有 three.js 從網路載入）
python scripts/viewer.py export out.html <work>/exp/camel_rig/camel/growcut_all unirig=<work>/exp/camel_rig/camel/unirig
# 或在伺服器上開服務，從清單選模型（本機用 ssh -L 8000:localhost:8000 gpu9 轉接）
python scripts/viewer.py serve <work>/exp/camel_rig/camel/*
```

模型可以是一個 `.glb`，或含 `rigged.glb` 的資料夾。資料夾內有 `stage1.npz` 時會附上擬合出的動作，
並把被切掉（凍結）的關節畫成灰色。用 `名字=路徑` 指定名稱。
滑鼠左鍵旋轉、右鍵平移、滾輪縮放；可切換蒙皮權重上色、線框、關節名稱，點關節看名字。

## 結果網站（scripts/site.py）

首頁列出所有比較；每個比較頁有同步影片（原視角 + ±45°、+90° 新視角，可切 Stage 1 / S1+ARAP）、數值表（點欄名畫長條圖）、Stage 1 loss 曲線，以及 3D rig 檢視器。

```bash
# 在 gpu9 上（要 torch 才能把 Stage 1 動作寫進 glb）
cd ~/animimic-davis/lida-v2
~/animimic-davis/venv-shape/bin/python scripts/site.py build ~/animimic-davis/site configs/exp/paper_dog.yaml -m gpu9
~/animimic-davis/venv-shape/bin/python scripts/site.py build ~/animimic-davis/site configs/site/camel_ae.yaml   # 手動跑的 run
python3 scripts/site.py serve ~/animimic-davis/site --port 8000
# 本機：ssh -L 8000:localhost:8000 gisgisgis@gpu9.cplab.cs.nycu.edu.tw，開 http://localhost:8000/
```

- 實驗 config：每個 input 一頁，每個 variant 一欄；在 config 加 `site: {title, note, labels}` 改標題與名稱。
- 不是 runner 跑的結果：寫一個列表 YAML（見 `configs/site/camel_ae.yaml`），指定每個 run 的資料夾、rig、影片和分數檔。
- `build` 只更新指定的頁，其他頁保留；首頁自動重列。3D 要用 http 開（`serve`），影片和數值直接開檔也能看。

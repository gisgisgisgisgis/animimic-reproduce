# legacy/：被 `scripts/run.py` + 設定檔取代的舊腳本

這些是 refactor-v2 之前的「一個變體一份 shell 腳本」。程式本身沒改，只是搬過來；
裡面的路徑（例如 `scripts/davis/step.sh`、`/home/kai1115/...`）還是舊的，直接跑不保證能動。
新的做法見 [../docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md)。

| 舊腳本 | 現在怎麼做 | 狀態 |
| --- | --- | --- |
| `davis/step.sh`、`step2.sh` | `configs/exp/davis_legfix.yaml` 的 `base` 變體（Hunyuan3D-2 + UniRig + AllTracker + VGGT） | 已移植 |
| `davis/step_t2.sh`、`step_t2mf.sh`、`step_t2mfc.sh` | `shape: {method: trellis2}` / `{method: trellis2_multi, multi_mode: mean|concat}`、`tracks: {method: cowtracker}` | 已移植，還沒在 gpu9 上跑過（我們的帳號沒有裝 TRELLIS.2） |
| `davis/step_limbs.sh` | 步驟 `legfix`（limb_pose → refine_shape --limbs）＋ `bake@legfix` | 已移植 |
| `davis/step_bon.sh`、`step_af.sh`、`step_bonf05.sh`、`rig_cand.sh`、`rig_of_n.sh` | best-of-N mesh（每一幀 × 多個 seed 生 mesh 再挑） | **還沒移植**：要先在我們的帳號裝 TRELLIS.2 |
| `davis/step_ref.sh`、`step_ref2.sh`、`step_legs.sh` | refine_shape 的 ref/pose/legs 變體 | **還沒移植**（`legfix` 只涵蓋 `--limbs`） |
| `davis/step_holdout.sh` | 在擬合的步驟加 `env: {ANIMAMIMIC_HOLDOUT: 0.2}`（例如 `stage1.env`；步驟自己的 env 算進快取的 hash） | 可以做，還沒寫成設定檔 |
| `davis/gpu_queue.py`、`oom_retry*.sh`、`finish_t2.sh` | runner 自己挑 GPU、排程、失敗只停那一條 chain；重跑只會補跑沒完成的步驟 | 已取代 |
| `remote/run_*.sh` | 同上，`-m <machine>` 選機器 | 已取代 |

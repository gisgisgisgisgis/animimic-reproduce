# 真實影片：DAVIS 駱駝的結果

輸入是 ActionMesh 官方 repo 的範例 `assets/examples/davis_camel`（DAVIS 資料集的駱駝，16 幀）。所有結果用同一個 rest mesh（第 0 幀用 Hunyuan3D-2 重建）、同一張貼圖、同一個相機，只差動作。做法和數字見上層 [README 第 12 節](../../README.md#12-1126-會議之後新增的實驗)。

| 檔案 | 內容 |
| --- | --- |
| `all_rigs_vs_actionmesh.mp4` / `.png` | 第一欄是輸入影片，後面依序是 ActionMesh、UniRig 原本 43 關節、均勻 109 關節、109 合併到 65、109 合併到 43（都是 Stage 1）。三排是輸入視角、+90°（從後面看）、−45° |
| `metrics_table.png` | 分數表：↑ 越高越好、↓ 越低越好，每欄最好的標綠（ARAP 之後） |
| `rig_density.png` | 三種 rig 的關節分布：UniRig 原本 43、每根骨頭切兩段 86、全身均勻 109（紅點是新加的關節），側面和上面 |
| `merge_curve.png` | 不重新擬合、直接合併關節時，剩下幾個關節和表面最多移動多少（模型大小的 %） |
| `mesh_hunyuan3d.mp4` / `.png` | Hunyuan3D-2 從第 0 幀建出的 mesh 轉一圈：上排有貼圖，下排是灰色素模（只看形狀）。駝峰從前後看是一道薄脊，身體偏扁 |
| `leg_groups.png` | `tests/leg_crossing.py` 怎麼分四條腿（肚子以下 mesh 的連通塊），畫在第 0 幀上 |
| `leg_depth_view.png` | 從正面／後面看每一對腿：橫軸是離輸入相機的深度（相機在左邊），縱軸是高度。每排一種結果（ActionMesh、UniRig 43、均勻 109、109→43 的 Stage 1），第 0、4、8、12 幀。遠側前腿（紅）跑到近側前腿（綠）左邊就是交叉成 X；後腿（藍、橙）都沒有交叉 |
| `back_leg_tracks.png` | 第 0、4、7、11 幀兩條後腿的追蹤點（藍 = 掛在 mesh 近側後腿、紅 = 遠側後腿）。第 0 幀兩腿重疊處有些點掛錯腿 |

授權：輸入影片屬於 DAVIS 資料集，經 ActionMesh 的範例取得；ActionMesh 的結果依 ActionMesh 的授權（FAIR Noncommercial Research License）產生；mesh 和貼圖由 Hunyuan3D-2 產生，受 Tencent Hunyuan 非商業授權約束。

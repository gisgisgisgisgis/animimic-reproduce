# 用影片的誤差長出缺少的關節：結果

程式和做法在 [../../grow_from_residual/](../../grow_from_residual/)。例子是一隻張嘴的狗：mesh 由 Hunyuan3D-2 產生，骨架是 UniRig 的 45 個關節，沒有下顎。

誤差的單位是 px（512×512 的畫面），越低越好。主要的數字在 `results.json`。

## 三段影片

| 影片 | 怎麼來 | 和測試影片的動作差多少 |
| --- | --- | --- |
| 測試影片 | 自己寫好每一幀的關節角度，用同一個 mesh 算繪。每個點真正的位置都知道 | — |
| 第一版 LTX | LTX-2.3 生成，只給第 0 幀和文字 | 5.4 px，嘴只閉一次 |
| 對齊動作的 LTX | LTX-2.3 生成，多給測試影片的 9 個畫面 | 1.0 px。因為用了測試影片的畫面，**不能算獨立的證據** |

[three_videos.mp4](three_videos.mp4)：由左到右是上面三段影片。第一排是影片，第二排是 UniRig 原本的骨架，第三排是流程長完關節之後。

![三段影片](three_videos.jpg)

## 下顎的誤差

| | UniRig 原本 | 放在隨機位置（3 次平均） | 從誤差長出 1 個 | 手工的下顎 | 流程停下來時 |
| --- | --- | --- | --- | --- | --- |
| 測試影片 | 11.1 | 10.8 | **0.2** | 0.2 | 0.2 |
| 第一版 LTX | 13.1 | 12.9 | **2.1** | 2.8 | 1.4 |
| 對齊動作的 LTX | 12.8 | 12.5 | **1.1** | 1.2 | 1.3 |

- 不是多一個關節就會變好：放在隨機的位置幾乎沒有改善。
- 長出的下顎關節離手工的轉軸 3–6% 身長，帶動了 87–90% 的下顎皮膚，上嘴只帶到 0–5%。
- 擬合沒有看顏色。嘴巴附近的顏色差（0–255）也變小：15 → 3、18 → 12、19 → 9。

## 一輪一輪長

![誤差](residual.png)

綠點是影片裡的位置（追蹤點），紅點是 UniRig 的骨架放的位置，黑線是誤差。對齊動作的 LTX，第 20 幀。

![每一輪](rounds.png)

對齊動作的 LTX，由左到右是第 1、2、3 輪。上排的紅點是一直對不上的點，下排是長出的關節和它帶動的皮膚。

| 輪 | 一直對不上的點 | 誤差 | 長出什麼 |
| --- | --- | --- | --- |
| 1 | 295 個，下顎和舌頭 | 16.8 → 1.5 | 下顎 |
| 2 | 109 個，上吻 | 5.8 → 0.6 | 頭 |
| 3 | 43 個，尾巴 | 10.3 → 4.2 | 尾巴，**假的**（見下面） |
| 4 | 24 個 | 5.9 → 5.8 | 沒有降到一半，不留，停止 |

![骨架](rigs.png)

由左到右：UniRig 原本（45 個關節）、測試影片（47）、第一版 LTX（47）、對齊動作的 LTX（48）。黑色是 UniRig 的關節，彩色是長出來的，塗色是它帶動的皮膚。第一版 LTX 的第 2 個是舌頭，因為那段影片裡舌頭有收進嘴裡。

![轉軸](axis.png)

關節放在轉軸上的哪裡：左邊是一開始找到的點，在身體外面；右邊沿著同一條軸（虛線）挑身體裡的點。不能解釋的移動幾乎沒變（1.12% → 1.19% 身長）。

## 第 2 個關節其實是頭

![頭](head.png)

左邊是手工骨架的頭關節，右邊是測試影片長出的第 2 個關節，位置只差 0.9% 身長，但只帶動頭的前半（45%）。

| 測試影片，離標準答案 | 上吻，畫面 px | 上吻，3D（% 身長） | 下顎，3D（% 身長） |
| --- | --- | --- | --- |
| UniRig 原本 | 1.2 | 0.74 | 3.9 |
| 長下顎之後 | 2.0 | 0.92 | 0.8 |
| 再長這個 | 0.4 | 0.72 | 0.8 |

第 2 個關節讓畫面更準，但 3D 只是補回長下顎時變差的部分。

## 尾巴的關節是假的

![尾巴](tail.png)

尾巴的同一批 42 個點，第 12 幀：皮膚真正的位置、AllTracker 說的位置、UniRig 的骨架放的位置。

- AllTracker 偏了 14 px，UniRig 的骨架只偏 2 px。骨架不能讓皮膚沿著尾巴滑，所以誤差一直在，流程以為缺關節。
- 長了之後，離追蹤點變近（10.3 → 4.2 px），離真正的位置反而變遠（2.4 → 5.7 px）。**誤差變小不等於變準。**

## 換追蹤程式

追蹤點離真正的位置幾個 px，和長出的關節：

| 影片 | 追蹤程式 | 全部 | 下顎 | 上吻 | 尾巴 | 長出下顎 | 長出假尾巴 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 測試影片 | AllTracker | 0.57 | 1.08 | 0.81 | 4.32 | 有 | 沒有 |
| | CoTracker3 | 0.64 | 1.86 | 1.16 | 4.12 | 有 | 沒有 |
| | VimoTracker | 0.61 | 1.75 | 0.88 | 7.18 | 有 | **有** |
| 對齊動作的 LTX | AllTracker | 0.82 | 2.11 | 0.95 | 8.67 | 有 | **有** |
| | CoTracker3 | 0.88 | 2.37 | 1.37 | 3.71 | 有 | 沒有 |
| | VimoTracker | 0.78 | 2.16 | 1.20 | 8.41 | 有 | **有** |

沒有一種在每個地方都最好。CoTracker3 在這兩段沒有長出假關節，但在第一版 LTX 上沒有跟到嘴巴，連下顎都長不出來，所以現在還是用 AllTracker。

## LTX 的輸入

兩段都是 LTX-2.3（MLX，`--distilled -H 512 -W 512 -f 97 --frame-rate 24`），各取 32 幀。

第一版，seed 7，圖片只有第 0 幀。從前 80 格平均取 32 幀：

> The small cream-colored puppy pulls its tongue in and closes its mouth completely, keeps its lips shut for a moment, then opens its mouth wide again, and closes and opens it once more. It stays standing in the same spot, its body and legs do not move, its head stays in place. Plain white background. Static camera, no zoom.

對齊動作的版本，seed 21，每 3 格取 1 格，所以影片的第 f 幀就是 LTX 的第 3f 格。圖片是測試影片的第 0、7、12、15、18、22、26、29、31 幀，放在對應的格：

> The small cream-colored puppy closes its mouth, keeps it shut for a moment, opens it wide with its pink tongue out, then closes its mouth a second time, keeps it shut, and opens it wide again. The first time the mouth is shut its head dips slightly; the second time it lifts its muzzle upward. Its tail wags from side to side. It stays standing in the same spot, its body and legs do not move. Plain white background. Static camera, no zoom.

## 沒有放進來的

- 輸入資料（mesh、骨架、深度、追蹤點）：和其他結果一樣，不放在 Git 裡。
- 「把皮膚交給閒置的舊關節」的比較、追蹤程式和標準答案的比較、完整 Stage 1 的核對：只放數字，沒有放程式。

授權：mesh 和貼圖由 Hunyuan3D-2 產生，受 Tencent Hunyuan 非商業授權約束；影片由 LTX-2.3 產生，依其授權。CoTracker3 和 VimoTracker 的權重是 CC BY-NC 4.0。

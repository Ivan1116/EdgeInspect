# 少樣本工業異常偵測實驗報告

## 實驗協定

使用 MVTec AD 的 `bottle`、`screw`、`metal_nut`、`capsule`。雲端實驗使用 Linux x86_64 CPU、PyTorch 2.8.0+cpu、batch size 1 及 2 個 PyTorch 執行緒。實驗在同一組類別、seed 與 shot 內使用相同的正常參考影像、校正影像與測試樣本。門檻根據 8 張額外、獨立的訓練正常影像，用事先選定的 95% 經驗分位數與 `higher` 規則取得。以超過門檻為異常。測試集的影像標籤和像素遮罩用於評估。

可移植實作的結果分別以全測試集與限量子集呈現。全測試集包含四類共 490 張測試影像。限量子集在每類各取 12 張正常與 12 張異常影像，異常樣本依瑕疵類型輪流選取。兩組的 Pixel AUROC 格點不同，結果表保留 `test_scope` 與 `pixel_grid`。

## E1 共同協定基準

設定為 seed 11、2-shot、輸入 112×112。使用四類完整測試集，Pixel AUROC 以共同的 224×224 格點評估。下表為各類別先計算指標，再取四類等權平均。

| 指標 | SubspaceAD · DINOv2 Small · rank 16 | PatchCore · ResNet18 · 10% coreset |
|---|---:|---:|
| Image AUROC ↑ | 0.6868 | 0.6228 |
| Pixel AUROC ↑ | 0.9333 | 0.8761 |
| Defect Recall ↑ | 43.76% | 39.47% |
| False Positive Rate ↓ | 12.37% | 17.78% |
| 推論 P95 ↓ | 65.19 ms | 64.31 ms |
| 端到端 P95 ↓ | 89.28 ms | 91.76 ms |
| 峰值 RSS ↓ | 540.48 MiB | 407.12 MiB |
| 骨幹 P50 ↓ | 32.16 ms | 13.62 ms |
| 異常評分 P50 ↓ | 0.143 ms | 1.121 ms |
| 模型狀態大小 ↓ | 84.15 MiB | 10.63 MiB |
| 特徵儲存大小 ↓ | 25.50 KiB | 39.00 KiB |

在這組條件下，SubspaceAD 的影像與像素 AUROC 較高，PatchCore 的模型狀態與峰值 RSS 較小。SubspaceAD 的 PCA 狀態小於這組 PatchCore coreset，但骨幹計算 P50 仍約是後者 2.36 倍。因此需要同時看骨幹、特徵與評分成本，再解讀端到端延遲。以同一 seed 觀察，瓶身兩個方法的 Image AUROC 皆高於 0.94，螺絲均約為 0.5。整體平均會掩蓋這種物件差異。

## E1 上游基準的四類完整測試集

在 RTX 5060（8 GB）上完成四類、1／2／4-shot、三組 seed 的 108 組評估。每一個配置使用相同的 36 組切分，完整測試集共 490 張。表中 AUROC 以百分制呈現，每個 seed 先等權平均四個類別，再取三個 seed 的平均與樣本標準差。

| 方法 | 輸入（px） | Shot | Image AUROC（%） | Pixel AUROC（%） |
|---|---:|---:|---:|---:|
| PatchCore | 224 | 1 | 72.20 ± 0.74 | 93.10 ± 0.09 |
| PatchCore | 224 | 2 | 78.40 ± 3.84 | 94.78 ± 0.55 |
| PatchCore | 224 | 4 | 82.41 ± 0.70 | 95.99 ± 0.36 |
| SubspaceAD | 336 | 1 | 94.00 ± 2.36 | 98.11 ± 0.12 |
| SubspaceAD | 336 | 2 | 94.47 ± 1.60 | 98.27 ± 0.06 |
| SubspaceAD | 336 | 4 | 96.39 ± 0.68 | 98.35 ± 0.05 |
| SubspaceAD | 672 | 1 | 95.71 ± 1.78 | 98.31 ± 0.07 |
| SubspaceAD | 672 | 2 | 96.14 ± 0.94 | 98.43 ± 0.08 |
| SubspaceAD | 672 | 4 | 97.15 ± 0.19 | 98.51 ± 0.03 |

PatchCore 224 px 和 SubspaceAD 336 px 使用官方入口。SubspaceAD 672 px 使用本組的記憶體調整。同解析度下，單張參考影像的融合特徵與顯著圖皆與完整 attention 紀錄逐元素相同。這項核對涵蓋一張影像。上游 Giant 在桌機的品質結果與下方 Pi 的 Small 骨幹分別量測。[108 組明細](results/e1-four-class/E1-runs.csv) · [特徵核對](results/e1-four-class/feature-validation.json) · [重現命令](upstream/README.md)

## E2 少樣本比較

固定 seeds 11、22、33，在四類、兩種方法、三種 shot 數下完成 72 次量測。每類使用 24 張測試影像，Pixel AUROC 使用 128×128 格點。Image AUROC 以每 seed 的四類平均報告均值與樣本標準差，其餘指標報告四類三個 seeds 的平均。

| Shots | 方法 | Image AUROC | Pixel AUROC | Recall | FPR |
|---:|---|---:|---:|---:|---:|
| 1 | SubspaceAD | 0.6759 ± 0.0608 | 0.9420 | 38.89% | 11.11% |
| 1 | PatchCore | 0.6418 ± 0.0288 | 0.8641 | 27.08% | 6.25% |
| 2 | SubspaceAD | 0.6672 ± 0.0571 | 0.9444 | 40.97% | 10.42% |
| 2 | PatchCore | 0.6545 ± 0.0301 | 0.8949 | 37.50% | 11.11% |
| 4 | SubspaceAD | 0.6829 ± 0.0419 | 0.9508 | 40.97% | 14.58% |
| 4 | PatchCore | 0.6788 ± 0.0276 | 0.9181 | 45.14% | 15.97% |

從 1-shot 增至 4-shot 時，PatchCore 的平均 Recall 增加約 18 個百分點，FPR 也增加約 10 個百分點。SubspaceAD 的 Pixel AUROC 提升約 0.009，Image AUROC 的變化小於三個 seeds 的標準差。兩者都需要用足夠的正常校正影像驗證最終產線門檻。

## E3／E4 特徵壓縮

固定 2-shot、seed 11、112×112 輸入，使用和 E2 相同的限量測試集。表內為四類平均值。特徵儲存計算 PCA 的均值與基底，或 coreset 保留向量的位元組數。

| 配置 | 特徵儲存 | Image AUROC | Pixel AUROC | 異常評分 P50 |
|---|---:|---:|---:|---:|
| SubspaceAD，rank 8 | 13.50 KiB | 0.6684 | 0.9311 | 0.146 ms |
| SubspaceAD，rank 16 | 25.50 KiB | 0.6771 | 0.9483 | 0.145 ms |
| SubspaceAD，rank 32 | 49.50 KiB | 0.7170 | 0.9520 | 0.157 ms |
| PatchCore，2.5% | 9.00 KiB | 0.5417 | 0.6390 | 0.167 ms |
| PatchCore，5% | 19.00 KiB | 0.6163 | 0.8481 | 0.157 ms |
| PatchCore，10% | 39.00 KiB | 0.6354 | 0.8970 | 0.201 ms |
| PatchCore，25% | 98.00 KiB | 0.6719 | 0.9078 | 0.208 ms |

由 rank 32 壓至 rank 8，特徵空間減少 72.7%，Image AUROC 降低 0.0486。PatchCore 由 25% 降至 2.5% 時，特徵空間減少 90.8%，Pixel AUROC 由 0.9078 降至 0.6390。這兩組的異常評分 P50 變動約為百分之一至百分之四毫秒，較大的儲存節省只帶來有限的評分時間變化。

### RQ1　壓縮的代價如何隨 shot 數改變？

固定 224 px，使用部署版 DINOv2 Small 與 ResNet18，在四類全部 490 張測試影像上比較 8 個配置。1／2／4-shot 共用 E1 的巢狀正常樣本切分與 seeds 11、22、33，共 288 組。下表為壓縮後減去壓縮前的 AUROC **百分點**。先在同一類別、shot、seed 內配對，再等權平均四類與三個 seed。Pixel AUROC 採 128×128 格點。

| Shot | SubspaceAD rank 64 → 16，Image | SubspaceAD rank 64 → 16，Pixel | PatchCore 10% → 2.5%，Image | PatchCore 10% → 2.5%，Pixel |
|---|---:|---:|---:|---:|
| 1 | −2.32 | −1.31 | −4.37 | −15.35 |
| 2 | −3.51 | −1.43 | −4.75 | −5.91 |
| 4 | −3.61 | −1.54 | −2.79 | −3.08 |

**PatchCore 的 1-shot 定位對記憶庫壓縮最敏感。** 在 1-shot，10% 與 2.5% 分別保留 78 與 19 個向量，Pixel AUROC 由 93.18% 降至 77.83%。在 4-shot，兩者保留 313 與 78 個向量，Pixel AUROC 由 95.75% 降至 92.67%。其中 1-shot 的 `capsule` 與 `metal_nut` 定位降幅分別為 26.01 與 22.89 個百分點，`screw` 為 2.46 個百分點。較多正常樣本在相同比例下也增加了實際保留向量數，這個實驗量到兩者的合併效果。

**SubspaceAD 的定位降幅較穩定。** Rank 64 → 16 的參考特徵由 97.5 降到 25.5 KiB，在三種 shot 下的 Pixel AUROC 都下降約 1.3～1.5 個百分點。影像層級的影響依類別而異，例如 4-shot 的 `bottle` Image AUROC 維持相同，`capsule` 卻下降 13.66 個百分點。

另依上一節 112 px 的原條件補跑三種 shot，共 84 組（每類 24 張、seed 11）。其中原有的 28 組 2-shot 對照，擬合、校準與測試檔名均相符，Image AUROC、TP 與 FP 全數相同，Pixel AUROC 的最大絕對差為 0.00000024。兩種解析度的樣本範圍與 seed 數不同，請在各自的資料表內比較壓縮效果。[逐組結果與重跑方法](results/rq1-compression/) · [各配置平均與標準差](results/rq1-compression/summary.csv) · [配對差值與標準差](results/rq1-compression/paired.csv)

![四類完整測試集上，不同 PCA rank 與記憶庫比例在三種 shot 下的影像與定位 AUROC](results/rq1-compression/quality-224.png)

## E5 解析度與骨幹

維持 E3／E4 的測試範圍、seed 和 shot，從 112 提高至 168 像素。兩個配置的四類平均 Image AUROC 都提升。PCA rank 固定後，SubspaceAD 的特徵儲存維持 25.50 KiB。PatchCore 保留固定比例，影像產生的 patch 數量增加後，memory bank 由 39.00 KiB 增至 88.00 KiB。

| 可移植配置 | 輸入 | Image AUROC | Pixel AUROC | 端到端 P95 | 峰值 RSS |
|---|---:|---:|---:|---:|---:|
| DINOv2 Small · rank 16 | 112 px | 0.6771 | 0.9483 | 61.76 ms | 539.08 MiB |
| DINOv2 Small · rank 16 | 168 px | 0.7361 | 0.9542 | 107.01 ms | 542.49 MiB |
| ResNet18 · coreset 10% | 112 px | 0.6354 | 0.8970 | 52.42 ms | 407.17 MiB |
| ResNet18 · coreset 10% | 168 px | 0.7031 | 0.9308 | 58.78 ms | 407.05 MiB |

骨幹比較另使用每類 8 張正常與 8 張異常測試影像，完成四類共 32 次量測。維持 2-shot、seed 11 與 128×128 像素評估格點。SubspaceAD 固定 rank 64，PatchCore 固定 10% coreset。以下為此子集的四類平均。 [骨幹比較原始結果](results/cloud-backbones/runs.csv) · [骨幹比較 Pareto 圖](results/cloud-backbones/pareto.png)

| 骨幹 | 輸入 | Image AUROC | Pixel AUROC | 端到端 P95 | 峰值 RSS |
|---|---:|---:|---:|---:|---:|
| DINOv2 Small | 112 px | 0.7227 | 0.9635 | 79.48 ms | 539.94 MiB |
| DINOv2 Base | 112 px | 0.7891 | 0.9661 | 170.53 ms | 789.64 MiB |
| DINOv2 Small | 168 px | 0.7812 | 0.9729 | 115.39 ms | 541.70 MiB |
| DINOv2 Base | 168 px | 0.7891 | 0.9720 | 250.45 ms | 794.23 MiB |
| ResNet18 | 112 px | 0.6680 | 0.9293 | 52.60 ms | 407.13 MiB |
| Wide ResNet50 | 112 px | 0.6836 | 0.9279 | 73.60 ms | 714.56 MiB |
| ResNet18 | 168 px | 0.7344 | 0.9485 | 54.41 ms | 407.14 MiB |
| Wide ResNet50 | 168 px | 0.7500 | 0.9584 | 109.60 ms | 714.56 MiB |

在 168 px 下，DINOv2 Base 相對 Small 的 Image AUROC 增加約 0.008，端到端 P95 約為 2.17 倍。Wide ResNet50 相對 ResNet18 的 Image AUROC 增加約 0.016，端到端 P95 約為 2.01 倍。這些結果能界定雲端 CPU 上的候選配置，板端因運算裝置不同需要各自量測。

## 雲端 Pareto 比較

下圖對同一組類別、seed 與測試影像比較。實心代表在 Image AUROC、Pixel AUROC、端到端 P95 延遲和峰值 RSS 的共同目標下位於 Pareto 前緣，點大小表示峰值 RSS。這組 2-shot 限量測試中，DINOv2 Small 168 px 的影像與像素 AUROC 最高，ResNet18 168 px 的峰值 RSS 與延遲較低，可以作為另一個部署候選。板端取捨需以 E6 的硬體資料重算。 [原始結果](results/cloud/runs.csv) · [配對壓縮比較](results/cloud-ablation/pareto.csv)

![雲端 CPU 的品質、延遲及記憶體 Pareto 圖](results/cloud-ablation/pareto.png)

## E6 實機延遲與記憶體

以 Pi 4B（8 GB）和 i7-14700（WSL2）對測 MVTec AD 的 `bottle`。兩台均使用 CPU、4 執行緒、batch size 1、2-shot 與 seeds 11、22、33。每組暖機 3 次，再評估完整 83 張影像。表中是含 PNG 解碼的端到端 P95（三個 seed 的中位數）與獨立行程自啟動至擬合、校準、推論的最高 RSS（三個 seed 的最大值）。

| 配置 | 輸入（px） | Pi P95（ms） | i7 P95（ms） | Pi RSS（MiB） | i7 RSS（MiB） |
|---|---:|---:|---:|---:|---:|
| PatchCore · ResNet18 | 224 | 279.5 | 34.9 | 400.3 | 397.5 |
| PatchCore · ResNet18 | 336 | 564.1 | 58.3 | 401.3 | 397.2 |
| SubspaceAD · DINOv2 Small | 224 | 756.5 | 78.1 | 548.6 | 513.6 |
| SubspaceAD · DINOv2 Small | 336 | 1761.1 | 158.6 | 574.1 | 532.7 |

Pi 連續量測的最高採樣溫度為 84.2°C，韌體曾回報限頻。結果反映該板的散熱與運轉條件。[完整比較表](results/e6-bottle-cpu/comparison.csv) · [比較圖](results/e6-bottle-cpu/latency-memory.png) · [溫度紀錄](results/e6-bottle-cpu/pi4b/thermal.csv)

### Pi 六層骨幹與特徵壓縮

另在 Pi 4B 以相同的 `bottle` 2-shot 切分與 224 px 比較五個配置，逐張輪替執行順序並重新量測各自的基準。延遲為三個 seed 各自計算單張百分位後的中位數，AUROC 為三個 seed 的平均。Pixel AUROC 使用 128×128 格點。表中骨幹大小按權重與持久緩衝區位元組計算。

| 配置 | 骨幹（MiB） | 參考特徵（KiB） | 端到端 P50（ms） | P95（ms） | Image AUROC（%） | Pixel AUROC（%） |
|---|---:|---:|---:|---:|---:|---:|
| SubspaceAD 12 層，rank 64 | 84.15 | 97.5 | 720.9 | 733.3 | 99.76 | 98.55 |
| SubspaceAD 6 層，rank 64 | 43.51 | 97.5 | 413.4 | 424.0 | 99.76 | 98.55 |
| SubspaceAD 12 層，rank 16 | 84.15 | 25.5 | 718.3 | 730.8 | 99.76 | 97.33 |
| PatchCore 10% coreset | 10.63 | 156.0 | 274.1 | 282.4 | 98.33 | 98.19 |
| PatchCore 2.5% coreset | 10.63 | 39.0 | 270.7 | 277.7 | 97.43 | 96.02 |

### Pi 4B 的 1／2／4-shot 配對結果

這三種 shot 共用 83 張瓶身影像（20 張正常、63 張瑕疵）。每個 shot 評估五個配置、三個 seed。兩個差值欄都用壓縮後減去壓縮前，單位是 AUROC 百分點。

| Shot | 十二層 → 六層端到端 P50（ms） | P50 降幅 | PCA rank 64 → 16 的 Pixel AUROC 差值 | 記憶庫 10% → 2.5% 的 Pixel AUROC 差值 |
|---|---:|---:|---:|---:|
| 1 | 721.0 → 411.9 | 42.9% | −1.10 個百分點 | −10.03 個百分點 |
| 2 | 720.9 → 413.4 | 42.7% | −1.22 個百分點 | −2.17 個百分點 |
| 4 | 732.5 → 421.0 | 42.5% | −1.21 個百分點 | −0.67 個百分點 |

在 747 次「同一影像、同一 shot、同一 seed」的配對中，rank 64 的六層與十二層 SubspaceAD 異常分數、PASS／FAIL 判定及原尺寸熱圖雜湊逐張相同，九組校準門檻也相同。六層版保留第 3～6 層的特徵，省下讀取這些特徵後的骨幹計算。PatchCore 的記憶庫縮到 2.5% 時，1-shot 定位損失最大。與桌機 224 px 瓶身結果逐組核對，兩種 PCA rank 與兩種記憶庫比例共 36 組配對，Image AUROC 全部相同，Pixel AUROC 最大絕對差小於 0.00000008（0～1 尺度）。

1-shot 的 seed 33 曾於計時途中暫停，表內採用從暖機到最後一張均連續執行的重測結果。延遲取同一 shot 內的配對配置作比較，各次板溫與韌體旗標收錄於原始 JSON。[三種 shot 的 15 個配置結果](results/rq1-compression/pi-bottle-comparison.csv) · [1-shot 逐張驗證](results/rq1-compression/pi-bottle-shot-1/validation.csv) · [2-shot 逐張驗證](results/pi-compression-bottle/validation.csv) · [4-shot 逐張驗證](results/rq1-compression/pi-bottle-shot-4/validation.csv)

## 板端實驗與展示

提供 Pi 4B 與 Jetson Thor 共用 E6 部署與量測腳本、ESP32 接線和韌體。ESP32 Dev Module 的交叉編譯通過，Arduino CLI 1.3.1 與 Espressif core 2.0.17 下使用 264,385 bytes 程式空間，靜態全域資料 21,424 bytes。以 Linux 虛擬序列埠驗證了觸發、PASS／FAIL 回覆及看板可讀取的檢測結果。Pi 4B 的 CPU 量測見上節。Jetson Thor 對照、實際相機擷取與警示燈仍待實機驗證。 [板端部署與驗收](deployment/README.md) · [ESP32 燒錄與接線](firmware/README.md)

## 重跑本報告的抽樣規模

下列命令使用各自的輸出資料夾，會保留已完成的組合。建立 `portable` 的三個階段時，用 `--resume` 合併重複的設定與實驗標記。

```bash
python -m edgead.benchmark --data data/mvtec-ad --suite portable \
  --experiments E1 --shots 2 --seeds 11 --pixel-resolution 224 --threads 2 \
  --out results/local/portable --resume

python -m edgead.benchmark --data data/mvtec-ad --suite portable \
  --experiments E1 E2 --max-test-per-label 12 --pixel-resolution 128 --threads 2 \
  --out results/local/portable --resume

python -m edgead.benchmark --data data/mvtec-ad --suite portable \
  --experiments E3 E4 E5 --shots 2 --seeds 11 --max-test-per-label 12 \
  --pixel-resolution 128 --threads 2 --out results/local/portable --resume

python -m edgead.benchmark --data data/mvtec-ad --suite full --experiments E5 \
  --resolutions 112 168 --shots 2 --seeds 11 --max-test-per-label 8 \
  --pixel-resolution 128 --threads 2 --out results/local/backbones --resume

python -m edgead.report --inputs results/local/portable/runs.json \
  --experiments E3 E4 E5 --out results/local/ablation --plot
```

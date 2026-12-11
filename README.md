# 基於硬體感知特徵壓縮之少樣本工業異常偵測

第 11 組期末專題。以同一份正常影像切分比較 SubspaceAD 與 PatchCore，量化少樣本條件下的瑕疵偵測品質、推論延遲與記憶體，並將模型接到檢測看板和 ESP32 觸發流程。 [專題規格](https://hackmd.io/@clare8151214/B1HbfteJXe)

| 模型 | 預訓練特徵 | 正常樣本表示 | 壓縮控制 |
|---|---|---|---|
| SubspaceAD | DINOv2 with Registers 的 patch tokens | PCA 平均值與低維基底 | `rank`。設為 0 時保留 99% 訓練特徵變異 |
| PatchCore | ImageNet 預訓練 Wide ResNet50 或 ResNet18 的 layer2／layer3 | Coreset memory bank | `coreset` 保留比例，使用 1-NN 異常距離 |

兩種模型都凍結骨幹，只以少量正常影像建立類別參考。研究程式提供共通評估協定下的可移植實作。官方原版所需的資料切分、固定版本和命令列在 [上游 E1 重現流程](upstream/README.md)。 [SubspaceAD 論文](https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html) · [PatchCore 論文](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html)

```mermaid
flowchart LR
    Train[正常參考影像] --> Fit[PCA 或 Coreset]
    Sensor[ESP32 感測器] -->|USB 觸發| Input[取像或讀取樣本]
    Input --> Inference[CPU 或 CUDA 推論]
    Fit --> Inference
    Inference --> Dashboard[看板分數、熱圖與效能]
    Inference -->|USB 判定| LED[ESP32 警示燈]
```

## 啟動檢測看板

在 Linux 上使用 Python 3.10 以上。合成展示可以離線啟動，會產生有標註的示意樣本。看板可切換類別、模型與 shot 數，檢測內建樣本或上傳影像，並查閱熱圖、推論時間、執行資源和實驗紀錄。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m edgead.server --port 3000
```

使用真實 MVTec AD 影像時，先安裝符合硬體的 PyTorch 與 torchvision，再啟動真實模式。以下命令適用於一般 Linux CPU。Jetson Thor 請採用 [板端安裝指引](deployment/README.md)。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python -m pip install -r requirements-models.txt
python -m edgead.fetch_mvtec --out data/mvtec-ad
python -m edgead.server --data data/mvtec-ad --device cpu --port 3000
```

第一次載入會取得預訓練權重。可設定 `TORCH_HOME` 指定 CNN 權重快取，並以 `EDGEAD_DINO_MODEL_DIR` 指向包含 `dinov2-with-registers-small/` 等 Hugging Face 模型目錄的離線權重根目錄。看板在 `http://localhost:3000`，FastAPI 介面文件在 `/docs`。

資料讀取 `類別/train/good/`、`類別/test/<瑕疵>/`、`類別/ground_truth/<瑕疵>/`，測試正常影像位於 `test/good/`。下載程式以固定版本鏡像取得 `bottle`、`screw`、`metal_nut`、`capsule`，驗證檔案大小及 LFS SHA-256，並保留原始授權檔。資料集採 CC BY-NC-SA 4.0。 [MVTec AD 資料集](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [固定版本鏡像](https://huggingface.co/datasets/foersben/mvtec-ad/tree/c75b39616f84db43677bcc8228caaafaf5096d7f)

## Pi 4B 六層壓縮模型

看板可用 `--subspace-backbone dinov2-small-6block` 選用六層 DINOv2 Small。先從公開的十二層 checkpoint 匯出六層權重，再啟動服務。在 Pi 4B 的 224 px 瓶身測試中，1／2／4-shot 的端到端 P50 降低 42.5%～42.9%。三組 seed 合計 747 次配對，分數、判定與原尺寸熱圖均逐張相同。[權重匯出與啟動步驟](deployment/README.md#在-pi-上選用六層-subspacead) · [三種 shot 的壓縮量測](results/rq1-compression/pi-bottle-comparison.csv)

## 重跑評估

每類使用固定 seeds `11`、`22`、`33`，在同一 seed 內嵌套抽取 1／2／4 張正常影像。同一對照組共用正常影像檔名與測試檔案。另留 8 張訓練正常影像校正門檻，取事先固定的 95% 經驗分位數（`higher`），以 `score > threshold` 判定異常。在 8 張校正影像下此規則會取最高校正分數。測試瑕疵與遮罩只進入指標計算。

```bash
python -m edgead.benchmark --data data/mvtec-ad --suite portable \
  --experiments E1 E2 E3 E4 E5 --pixel-resolution 128 --out results/local/portable --resume
```

- **E1／E2** 使用共同測試集比較兩種方法，並改變正常訓練影像數。官方原版另用 [上游 E1 重現流程](upstream/README.md)。
- **E3／E4** 固定解析度與骨幹，改變 PCA rank 或 coreset。紀錄中同時有要求值和實際保留量。
- **E5** 比較解析度與骨幹。`portable` 著重 DINOv2 Small 與 ResNet18 的解析度比較。`full` 同時加入 DINOv2 Base 與 Wide ResNet50，搭配 `--resolutions 112 168` 可縮短執行時間。
- **E6** 在 Pi 4B 和 Jetson Thor 上使用 [板端腳本](deployment/run-e6.sh) 量測相同設定。ESP32 燒錄、GPIO 接線及 UART 協定在 [韌體說明](firmware/README.md)。
- **E7** 局部紋理感知壓縮列為進階研究，可用固定遮罩面積分組分析細小瑕疵的定位品質。

`--plan` 顯示實驗矩陣，`--resume` 保留完成的列。預設 Pixel AUROC 用原圖解析度；`--pixel-resolution 128` 用相同的 128×128 評估格點。`--max-test-per-label` 可執行固定的限量子集，輸出會記錄範圍。以預先固定的設定跑實驗，再用相同條件的列比較。

每次執行輸出 `runs.json`、`runs.csv`、`pareto.json`、`pareto.csv` 和 `summary.md`。結果包含 Image／Pixel AUROC、Recall、FPR、推論與端到端 P50／P95、吞吐量、峰值 RSS、適用時的 CUDA 記憶體，以及模型和特徵位元組數。端到端包含檔案解碼與模型推論，排除事前擬合、門檻校正、網路和看板渲染。量測用 batch size 1，結果內記錄裝置與暖機次數。

Pareto 比較在相同資料範圍、校正設定、shot、硬體與類別／seed 覆蓋範圍下，最大化 Image／Pixel AUROC，並最小化端到端 P95 與峰值 RSS。模型權重與特徵狀態的位元組數可用來檢查壓縮節省的部署空間。合成展示、雲端 CPU、Pi 4B 和 Thor 各有獨立的資料來源與硬體欄位。

```bash
python -m pip install matplotlib
python -m edgead.plot_results --pareto results/local/portable/pareto.json \
  --out results/local/portable/pareto.png
```

## 下載與交付

- [實驗與部署報告](REPORT.md)
- [四類 E1 共 108 組量測](results/e1-four-class/E1-runs.csv) · [E1 批次執行與核對工具](upstream/e1/)
- [RQ1 的 1／2／4-shot 配對壓縮結果、原始數據與重跑方式](results/rq1-compression/)
- [Pi 與桌機 CPU 延遲及記憶體](results/e6-bottle-cpu/comparison.csv) · [Pi 壓縮量測及驗證程式](experiments/pi_compression/)
- [邊緣平台與 ESP32 部署說明](deployment/README.md)
- [上游 E1 重現流程](upstream/README.md)

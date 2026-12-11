# RQ1　正常樣本數與特徵壓縮

比較同一種模型在 1、2、4 張正常擬合影像下，降低 PCA 維度或縮小 PatchCore 記憶庫後的品質變化。SubspaceAD 使用部署版 DINOv2 Small，PatchCore 使用 ResNet18。shot 僅計入擬合用的正常影像，另有 8 張獨立正常影像用於校準。同一類別與 seed 的 1／2／4-shot 共用校準集，擬合集依序包含前一組的檔案。

| 資料 | 輸入 | 測試影像 | Seed | PCA rank | 記憶庫保留比例 | 配置結果 |
|---|---:|---|---|---|---|---:|
| [原消融設定](runs-112.csv) | 112 px | 四類各取 12 張正常、12 張異常，共 96 張 | 11 | 8、16、32 | 2.5%、5%、10%、25% | 84 |
| [四類完整測試集](runs-224.csv) | 224 px | bottle、screw、metal_nut、capsule，共 490 張 | 11、22、33 | 8、16、32、64 | 2.5%、5%、10%、25% | 288 |

[彙總表](summary.csv) 先在每個 seed 內等權平均四類的 Image AUROC 與 Pixel AUROC，再計算各 seed 的平均與樣本標準差。像素統一在 128×128 格點計算。單一 seed 的標準差留白。[配對差值](paired.csv) 以壓縮後減去同一 shot、seed、類別的參考配置，單位為 0～1 的 AUROC，乘以 100 即為百分點。每個 shot 都用相同的測試影像，同一張影像跨 seed 只計一次獨立測試樣本。

![224 px 四類完整測試集的影像及像素 AUROC](quality-224.png)

## Pi 4B 瓶身配對實測

[15 個配置的比較表](pi-bottle-comparison.csv) 收錄三種 shot 在板端的實際延遲、參考特徵大小及 Image／Pixel AUROC。每種 shot 跑五個配置、三組 seed，同一組的 83 張影像輪替配置順序，端到端延遲含 PNG 解碼。每個 seed 各自計算 P50 與 P95，再取三者的中位數。AUROC 取三個 seed 的平均。1-shot 的 seed 33 採用獨立、連續的重測。

每組原始 CSV 含逐張分數、判定、延遲與原尺寸熱圖的 SHA-256，JSON 含擬合與校準檔名、板溫與韌體旗標。[1-shot 原始紀錄](pi-bottle-shot-1/) · [2-shot 原始紀錄](../pi-compression-bottle/) · [4-shot 原始紀錄](pi-bottle-shot-4/) · [板端重跑與彙整方式](../../deployment/README.md#重跑-pi-的壓縮比較)

## 重跑品質比較

在專案根目錄安裝模型依賴、備妥 MVTec AD 與專案所用的 DINOv2 Small 和 ResNet18 權重。若使用本機權重，將 `EDGEAD_DINO_MODEL_DIR` 指向含 `dinov2-with-registers-small/` 的目錄，將 `TORCH_HOME` 指向含 `hub/checkpoints/` 的快取。

```bash
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
out=results/local/rq1
for side in 112 224; do
  python -m experiments.rq1.evaluate --data data/mvtec-ad \
    --resolution "$side" --out "$out/runs-$side.csv"
done
python -m experiments.rq1.summarize "$out"
```

安裝 Matplotlib 後可執行 `python -m experiments.rq1.plot "$out"` 重建四類比較圖。

本次使用 i7-14700 CPU、Python 3.11.15、PyTorch 2.8.0+cpu、torchvision 0.23.0+cpu、transformers 4.57.6、NumPy 2.4.6、SciPy 1.17.1、Pillow 13.0.0。每個類別與骨幹只提取一次凍結特徵，每組配置個別從擬合影像建立 PCA 或記憶庫。每組另取首張測試影像走完整 `predict` 路徑，逐值比對異常分數與原尺寸熱圖。CSV 的 `split_id` 由該次實際使用的擬合、校準、測試與遮罩的相對路徑及檔案大小產生。TP／FP 使用校準分數的第 95 百分位（`higher`）為門檻，嚴格大於門檻才判為異常。

| 權重檔案 | SHA-256 |
|---|---|
| DINOv2 Small · model.safetensors | `78e7f952c5af83cf6da38f08ff52b062bbe00c1adf39c4c7e0361969f27abae7` |
| ResNet18 · resnet18-f37072fd.pth | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |

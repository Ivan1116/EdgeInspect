# 邊緣設備部署與 E6 實測

在 Raspberry Pi 4B 使用 ARM CPU，在 Jetson Thor 使用 CUDA。兩台設備使用同一版專案、同一份 MVTec AD 與相同的模型設定執行 E6。執行腳本會讀取 Linux 的實體板型與推論裝置資訊，並把環境記在 `hardware-context.json`。

## 準備執行環境

將專案和 MVTec AD 的 `bottle`、`screw`、`metal_nut`、`capsule` 四個類別複製到兩塊板子。資料集根目錄下一層應該是類別名稱。

- **Raspberry Pi 4B** 使用 64 位元 Raspberry Pi OS 和 ARM64 Python。可在 Python 虛擬環境內依根目錄 [README](../README.md) 安裝 CPU 版依賴。用 `uname -m` 確認是 `aarch64`。依 Python 版本選擇相容的 PyTorch 與 torchvision CPU 套件。 [PyTorch 安裝指引](https://pytorch.org/get-started/locally/)
- **Jetson Thor** 使用對應板卡的 JetPack 7 與 NVIDIA 支援的 PyTorch CUDA 環境。依已安裝的 JetPack、Python 和 CUDA 選擇相容的 PyTorch 與 torchvision。完成後執行下面的 CUDA 測試。 [JetPack](https://developer.nvidia.com/embedded/jetpack) · [NVIDIA PyTorch for Jetson](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/)

```bash
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__); print(torch.cuda.is_available()); print(torch.zeros(1, device="cuda").device)'
```

正式量測前，在兩台板上各確認一次預訓練權重可讀取。第一次下載權重需要網路。維持量測時的供電、散熱與電源模式，關閉其他推論服務。兩台板使用相同資料儲存條件，並保留來源檔案與設定以供重跑。

## 執行共同配置

分別在兩台板子上從專案根目錄執行。

```bash
# Raspberry Pi 4B
bash deployment/run-e6.sh pi4b /data/mvtec-ad results/e6-pi4b

# Jetson Thor
bash deployment/run-e6.sh jetson-thor /data/mvtec-ad results/e6-thor
```

E6 使用相同的 DINOv2 Small、ResNet18、224／336 解析度、1／2／4-shot 與 seeds 11、22、33。腳本預設將 OpenMP、OpenBLAS 與 MKL 執行緒數設成 4，會保留已明確指定的值並記錄到環境資料。腳本須能讀到板卡的 `/proc/device-tree`。若用容器執行，需將主機該目錄以唯讀方式呈現給容器。

請將輸出目錄放在有足夠空間的磁碟。計算原圖解析度的 Pixel AUROC 時會使用該目錄暫存分數。若量測中斷，可在原命令最後加上 `--resume`，保留已完成的組合並繼續執行。

保留兩台板子的 `runs.json`、`runs.csv` 與 `hardware-context.json`。用 `vcgencmd get_throttled` 記錄 Pi 量測結束時的節流狀態，用 `nvpmodel -q` 記錄 Thor 的電源模式。以同名配置比較共同測試的延遲與記憶體，並以各板獨立的 Pareto 前緣選擇部署設定。

```bash
python -m edgead.report \
  --inputs results/e6-pi4b/runs.json results/e6-thor/runs.json \
  --out results/e6-comparison
```

裝有 Matplotlib 時，在比較命令加上 `--plot` 可匯出 `pareto.png`，圖中的點大小對應行程峰值 RSS。

Thor 的高解析度與較大骨幹可另外執行 E5。分析時保留配置及裝置欄位。Torch CUDA 配置若無法啟動，記錄問題後先修正 JetPack 依賴再量測。兩塊板的效能數字需取自上述實機流程。

## 串接相機與 ESP32

在實際執行推論的板子上安裝專案的邊緣選用套件 `python -m pip install -r requirements-edge.txt`，依 [韌體說明](../firmware/README.md) 燒錄並接上 ESP32。以下 Raspberry Pi 範例使用第一台相機與 `/dev/ttyUSB0`，Thor 將 `--device` 改為 `cuda`。

```bash
python -m edgead.server --data /data/mvtec-ad --device cpu \
  --serial-port /dev/ttyUSB0 --camera 0 --port 3000 --host 0.0.0.0
```

`--camera` 可指定索引、影像裝置路徑或固定測試影像。省略時，實體觸發會對 Dashboard 選定的最後一張樣本執行檢測。若 Linux 沒有序列埠或相機的存取權，確認裝置路徑與目前使用者的 `dialout`／`video` 群組設定。

在同一網路開啟 `http://邊緣電腦IP:3000`，選擇產品類別與模型，先執行一次檢測以預載權重。工件放到感測器位置後，檢查畫面上的分數、熱圖、延遲與資源數據，並比對 ESP32 指示燈。使用固定測試影像可先驗證序列流程，插上相機後再驗證取像到判定的實機鏈路。

## 在 Pi 上選用六層 SubspaceAD

EdgeInspect 的 DINOv2 Small 預設融合第 3、4、5、6 個 Transformer 區塊的輸出。將前六個區塊匯出為獨立權重後，推論可以在第六個區塊結束。使用專案的 `dinov2-small-6block` 選項會保留原本的四層取值位置。

在專案根目錄執行。若已有原始十二層權重，直接將 `EDGEAD_DINO_MODEL_DIR` 設為其上層目錄，從匯出步驟開始。輸出目錄請使用新的路徑。

```bash
export EDGEAD_DINO_MODEL_DIR="$PWD/.cache/models"
hf download facebook/dinov2-with-registers-small \
  --revision 0d9846e56b43a21fa46d7f3f5070f0506a5795a9 \
  --include config.json model.safetensors \
  --local-dir "$EDGEAD_DINO_MODEL_DIR/dinov2-with-registers-small"
python -m edgead.export_prefix \
  --source "$EDGEAD_DINO_MODEL_DIR/dinov2-with-registers-small" \
  --out "$EDGEAD_DINO_MODEL_DIR/dinov2-with-registers-small-6block"

python -m edgead.server --data data/mvtec-ad --device cpu --threads 4 \
  --resolution 224 --rank 64 --subspace-backbone dinov2-small-6block
```

### 重跑 Pi 的壓縮比較

在 Pi 4B 的 Linux 環境執行，使用 `vcgencmd` 記錄溫度與韌體旗標。每個 shot 以相同的 `bottle` 切分、83 張影像和三組 seed，輪替五個配置的量測順序。每張都從 PNG 解碼到熱圖輸出完成才停止端到端計時。熱圖雜湊涵蓋原尺寸，Pixel AUROC 另用 128×128 格點計算。每個 seed 完成後才發布該組結果。

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
for shot in 1 2 4; do
  out="results/local/pi-compression/shot-$shot"
  python -m experiments.pi_compression.benchmark --models "$EDGEAD_DINO_MODEL_DIR" \
    --data data/mvtec-ad --out "$out" --shots "$shot" --seeds 11 22 33
  python -m experiments.pi_compression.summarize "$out" --shots "$shot"
done
```

若中斷，可以用 `--seeds` 只指定尚未完成的組別。每個 shot 使用獨立目錄。若程序在延遲計時中被暫停，可在新目錄完整重測該 seed，再與另外兩組連續量測彙整。

從 GitHub 取得的逐張紀錄可用下列命令重新計算。最後一個步驟核對三種 shot 的巢狀擬合切分、共用校準集，以及相同 seed 下每張測試影像的標籤與執行順序，再產生 15 列比較表。[跨 shot 的 Pi 完整結果](../results/rq1-compression/pi-bottle-comparison.csv)

```bash
rq=results/rq1-compression
python -m experiments.pi_compression.summarize "$rq/pi-bottle-shot-1" --shots 1
python -m experiments.pi_compression.summarize results/pi-compression-bottle --shots 2
python -m experiments.pi_compression.summarize "$rq/pi-bottle-shot-4" --shots 4
python -m experiments.pi_compression.compare_shots \
  --shot-1 "$rq/pi-bottle-shot-1" --shot-2 results/pi-compression-bottle \
  --shot-4 "$rq/pi-bottle-shot-4" --out "$rq/pi-bottle-comparison.csv"
```

### 重跑 Pi 與桌機的 CPU 對照

在 Pi 與 i7 桌機各執行下列命令。將 `board` 分別設為 `pi4b` 或 `desktop`。兩台使用相同的程式版本、權重與資料，PyTorch 使用 4 個 CPU 執行緒，batch size 為 1。這組量測使用預設十二層 Small 和 ResNet18，在 224／336 px 下產生熱圖，省略離線 Pixel AUROC 統計。

```bash
board=pi4b
python -m edgead.benchmark --experiments E6 --device cpu --hardware "$board" \
  --categories bottle --shots 2 --seeds 11 22 33 --threads 4 --warmup 3 \
  --skip-pixel --data data/mvtec-ad --out "results/local/e6-bottle/$board"
```

已提交的兩平台結果附有資料、權重與版本校驗，以及 Pi 溫度採樣。執行下列指令可從原始量測重建比較表與圖。自行量測的新資料可依同一目錄格式整理，Pi 的溫度表使用 `time,temperature,throttled,cpu_freq_khz` 欄位。[原始數據](../results/e6-bottle-cpu/)

```bash
python -m experiments.e6_cpu.summarize results/e6-bottle-cpu
python -m pip install matplotlib
python -m experiments.e6_cpu.plot results/e6-bottle-cpu
```

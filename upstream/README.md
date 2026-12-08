# E1 論文原版程式

這裡可以讓 SubspaceAD 與 PatchCore 的官方程式使用同一組 1、2、4-shot 正常影像。兩個程式保留各自的骨幹網路、前處理、後處理和 AUROC 定義，可用於核對專案統一評估中的 E1。

## 準備共用資料切分

在專案根目錄使用專案的 Python 環境執行。

```bash
python -m upstream.prepare_split --data data/mvtec-ad --out data/mvtec-upstream
```

預設使用 `bottle`、`screw`、`metal_nut`、`capsule`，每類取 1、2、4 張正常影像，重複種子 11、22、33。可以用 `--categories`、`--seeds`、`--shots` 和 `--calibration-count` 指定與統一評估相同的設定。每組輸出包含原始測試影像和遮罩的符號連結。`split.json` 記錄實際訓練檔名、保留校正檔名及測試影像和遮罩的對應。官方程式的 `train/good` 目錄只列出該組訓練影像。請保留原始資料的路徑，讓符號連結可以繼續讀取。

MVTec AD 的研究用途資料可先從原站取得。公開研究鏡像也保留這四類的原始資料結構。資料採 CC BY-NC-SA 4.0。引用資料時請註明 Bergmann 等人的 MVTec AD 論文與資料來源。[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [公開鏡像](https://huggingface.co/datasets/foersben/mvtec-ad)

```bash
hf download foersben/mvtec-ad --repo-type dataset \
  --revision c75b39616f84db43677bcc8228caaafaf5096d7f \
  --include 'bottle/*' 'screw/*' 'metal_nut/*' 'capsule/*' \
  --local-dir data/mvtec-ad
```

## 執行官方程式

在 GPU 工作站或 Jetson Thor 準備各自獨立的 Python 環境，依官方安裝說明裝好相容於平台的 PyTorch 和套件。以下範例跑 1-shot 和種子 11，並採用兩個上游專案發表的主要設定。先在專案根目錄開啟 Bash 並設定路徑。

```bash
project_root=$PWD
shots=1
seed=11
split_root="$project_root/data/mvtec-upstream/shot-$shots/seed-$seed"
results_root="$project_root/runs/upstream/shot-$shots/seed-$seed"
git clone https://github.com/CLendering/SubspaceAD.git "$HOME/SubspaceAD"
git -C "$HOME/SubspaceAD" checkout ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7fc
git clone https://github.com/amazon-research/patchcore-inspection.git "$HOME/patchcore-inspection"
git -C "$HOME/patchcore-inspection" checkout fcaa92f124fb1ad74a7acf56726decd4b27cbcad
```

在 SubspaceAD 專用環境執行。DINOv2 巨型模型取 7 層特徵，處理 672 像素影像，每張訓練影像擴增 30 次，PCA 保留 99% 解釋變異。`--k_shot` 啟用資料擴增，所有候選檔都已由共用切分選出。初次執行會下載約 4.55 GB 的模型權重。需要固定權重版本時可用 `hf download facebook/dinov2-with-registers-giant --revision 8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb --local-dir <模型目錄>` 下載，並將 `--model_ckpt` 指向下載目錄。 [SubspaceAD 安裝說明與預設](https://github.com/CLendering/SubspaceAD/tree/ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7fc) · [DINOv2 權重](https://huggingface.co/facebook/dinov2-with-registers-giant/tree/8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb)

```bash
(
  cd "$HOME/SubspaceAD" || exit
  python main.py --dataset_name mvtec_ad --dataset_path "$split_root" \
    --categories bottle screw metal_nut capsule --image_res 672 --k_shot "$shots" \
    --layers=-12,-13,-14,-15,-16,-17,-18 --agg_method mean \
    --model_ckpt facebook/dinov2-with-registers-giant --aug_count 30 \
    --pca_ev 0.99 --seed "$seed" --outdir "$results_root/subspacead"
)
```

在 PatchCore 專用環境執行。此設定使用 Wide ResNet-50、兩層局部特徵、10% 的近似貪婪 coreset 和一個最近鄰。預設安裝使用 CPU FAISS 執行近鄰搜尋，前向網路仍在 `--gpu 0` 指定的 GPU 執行。使用 GPU 版 FAISS 時可在 `patch_core` 選項中加入 `--faiss_on_gpu`，並在結果記錄使用的版本與裝置。 [PatchCore 安裝說明與預設](https://github.com/amazon-research/patchcore-inspection/tree/fcaa92f124fb1ad74a7acf56726decd4b27cbcad)

```bash
(
  cd "$HOME/patchcore-inspection" || exit
  PYTHONPATH=src python bin/run_patchcore.py --gpu 0 --seed "$seed" \
    --log_project mvtec-e1 --log_group patchcore "$results_root/patchcore" \
    patch_core -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1024 \
    --target_embed_dimension 1024 --anomaly_scorer_num_nn 1 --patchsize 3 \
    sampler -p 0.1 approx_greedy_coreset \
    dataset --resize 256 --imagesize 224 -d bottle -d screw -d metal_nut -d capsule \
    mvtec "$split_root"
)
```

## 報告結果

- SubspaceAD 的 `benchmark_results.csv` 和 PatchCore 的 `results.csv` 是各自原版的評估輸出。PatchCore 的 `instance_auroc` 是影像 AUROC，`full_pixel_auroc` 包含所有測試影像的像素。兩套上游工具對遮罩使用不同的縮放方式，解讀像素 AUROC 時須記錄前處理設定。
- 原版 PatchCore 在評估時會計算測試集上的最優像素 F1 門檻作為內部診斷。研究的 Recall 與 FPR 使用專案統一評估以保留正常影像校正的門檻。用同一套固定設定跑完各類別和種子，再彙整 AUROC，避免依測試結果調整配置。
- 原版 SubspaceAD 的巨型骨幹與 672 像素設定需要實際的 GPU 與足夠的 RAM。E6 的延遲、峰值記憶體和吞吐量由統一評估在各目標設備上實測並記錄，測試條件包括暖機、批次大小、執行緒和運算裝置。

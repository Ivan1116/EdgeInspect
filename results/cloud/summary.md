# Few-shot edge anomaly benchmark

108 measured runs. Data modes present: mvtec.

Pareto comparisons use the same dataset mode, hardware, shot count, calibration protocol, pixel grid, and category/seed coverage. Objectives maximize image AUROC and pixel AUROC (when collected) and minimize P95 end-to-end latency and peak process RSS.

Table values are category macro averages. Standard deviations across seed macro averages are available in the Pareto CSV. The sample size and timing scope are in the run records.

Limited test runs use a deterministic subset balanced across defect types where possible. A numbered pixel grid means masks and heatmaps were evaluated at that square resolution. A single-configuration group has no matched comparison.

| Group | Hardware | Data | Shots | Configuration | Image AUROC | Pixel AUROC | P95 E2E (ms) | Peak RSS (MiB) |
|---:|---|---|---:|---|---:|---:|---:|---:|
| 1 | cloud-x86_64 | mvtec | 2 | subspace/dinov2-small, 112px, rank 16 | 0.6868 | 0.9333 | 89.28 | 540.48 |
| 1 | cloud-x86_64 | mvtec | 2 | patchcore/resnet18, 112px, coreset 0.1 | 0.6228 | 0.8761 | 91.76 | 407.12 |
| 2 | cloud-x86_64 | mvtec | 1 | subspace/dinov2-small, 112px, rank 16 | 0.6759 | 0.9420 | 69.97 | 539.20 |
| 2 | cloud-x86_64 | mvtec | 1 | patchcore/resnet18, 112px, coreset 0.1 | 0.6418 | 0.8641 | 56.60 | 407.11 |
| 3 | cloud-x86_64 | mvtec | 2 | subspace/dinov2-small, 112px, rank 16 | 0.6672 | 0.9444 | 62.56 | 539.76 |
| 3 | cloud-x86_64 | mvtec | 2 | patchcore/resnet18, 112px, coreset 0.1 | 0.6545 | 0.8949 | 52.96 | 407.12 |
| 4 | cloud-x86_64 | mvtec | 4 | subspace/dinov2-small, 112px, rank 16 | 0.6829 | 0.9508 | 60.57 | 541.38 |
| 4 | cloud-x86_64 | mvtec | 4 | patchcore/resnet18, 112px, coreset 0.1 | 0.6788 | 0.9181 | 65.79 | 407.10 |
| 5 | cloud-x86_64 | mvtec | 2 | subspace/dinov2-small, 112px, rank 8 | 0.6684 | 0.9311 | 58.34 | 540.52 |
| 5 | cloud-x86_64 | mvtec | 2 | subspace/dinov2-small, 112px, rank 32 | 0.7170 | 0.9520 | 87.79 | 539.75 |
| 5 | cloud-x86_64 | mvtec | 2 | patchcore/resnet18, 112px, coreset 0.025 | 0.5417 | 0.6390 | 30.77 | 407.03 |
| 5 | cloud-x86_64 | mvtec | 2 | patchcore/resnet18, 112px, coreset 0.05 | 0.6163 | 0.8481 | 50.87 | 407.01 |
| 5 | cloud-x86_64 | mvtec | 2 | patchcore/resnet18, 112px, coreset 0.25 | 0.6719 | 0.9078 | 51.63 | 407.04 |
| 5 | cloud-x86_64 | mvtec | 2 | subspace/dinov2-small, 168px, rank 16 | 0.7361 | 0.9542 | 107.01 | 542.49 |
| 5 | cloud-x86_64 | mvtec | 2 | patchcore/resnet18, 168px, coreset 0.1 | 0.7031 | 0.9308 | 58.78 | 407.05 |

# Few-shot edge anomaly benchmark

32 measured runs. Data modes present: mvtec.

Pareto comparisons use the same dataset mode, hardware, shot count, calibration protocol, pixel grid, and category/seed coverage. Objectives maximize image AUROC and pixel AUROC (when collected) and minimize P95 end-to-end latency and peak process RSS.

Table values are category macro averages. Standard deviations across seed macro averages are available in the Pareto CSV. The sample size and timing scope are in the run records.

Limited test runs use a deterministic subset balanced across defect types where possible. A numbered pixel grid means masks and heatmaps were evaluated at that square resolution. A single-configuration group has no matched comparison.

| Group | Hardware | Data | Shots | Configuration | Image AUROC | Pixel AUROC | P95 E2E (ms) | Peak RSS (MiB) |
|---:|---|---|---:|---|---:|---:|---:|---:|
| 1 | cloud-x86_64 | mvtec | 2 | subspace/dinov2-small, 112px, rank 64 | 0.7227 | 0.9635 | 79.48 | 539.94 |
| 1 | cloud-x86_64 | mvtec | 2 | subspace/dinov2-base, 112px, rank 64 | 0.7891 | 0.9661 | 170.53 | 789.64 |
| 1 | cloud-x86_64 | mvtec | 2 | patchcore/resnet18, 112px, coreset 0.1 | 0.6680 | 0.9293 | 52.60 | 407.13 |
| 1 | cloud-x86_64 | mvtec | 2 | subspace/dinov2-small, 168px, rank 64 | 0.7812 | 0.9729 | 115.39 | 541.70 |
| 1 | cloud-x86_64 | mvtec | 2 | subspace/dinov2-base, 168px, rank 64 | 0.7891 | 0.9720 | 250.45 | 794.23 |
| 1 | cloud-x86_64 | mvtec | 2 | patchcore/wide_resnet50_2, 168px, coreset 0.1 | 0.7500 | 0.9584 | 109.60 | 714.56 |
| 1 | cloud-x86_64 | mvtec | 2 | patchcore/resnet18, 168px, coreset 0.1 | 0.7344 | 0.9485 | 54.41 | 407.14 |

"""Audit paired Pi measurements and summarize the three seed-level results."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

VARIANTS = ("full-r64", "tailcut-r64", "full-r16", "bank-10pct", "bank-2.5pct")
metrics = (
    "e2e_ms_p50",
    "e2e_ms_p95",
    "infer_ms_p50",
    "infer_ms_p95",
    "scoring_ms_p50",
    "backbone_ms_p50",
)


def dump_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, seeds, shots=2):
    grouped = {variant: [] for variant in VARIANTS}
    validations = []
    reference_images = None
    for seed in seeds:
        run = json.loads((root / f"seed-{seed}.json").read_text())
        with (root / f"seed-{seed}-images.csv").open() as file:
            images = list(csv.DictReader(file))
        assert len(images) == 415 and len(run["rows"]) == 5
        assert len(run["fit"]) == run.get("shots", shots) == shots and len(run["calibration"]) == 8
        assert set(run["fit"]).isdisjoint(run["calibration"])
        assert {r["variant"] for r in run["rows"]} == set(VARIANTS)
        observations = {}
        for row in run["rows"]:
            variant = row["variant"]
            selected = {r["image"]: r for r in images if r["variant"] == variant}
            assert len(selected) == row["n"] == 83
            if reference_images is None:
                reference_images = set(selected)
            assert set(selected) == reference_images
            assert {int(r["seed"]) for r in selected.values()} == {seed}
            assert Counter(r["label"] for r in selected.values()) == {"0": 20, "1": 63}
            order = Counter(int(r["position"]) for r in selected.values())
            assert set(order) == set(range(5)) and max(order.values()) - min(order.values()) <= 1
            for key in metrics:
                name, percentile = key.rsplit("_p", 1)
                computed = float(
                    np.percentile([float(r[name]) for r in selected.values()], int(percentile))
                )
                assert math.isclose(row[key], computed)
            normals = [float(r["score"]) for r in selected.values() if r["label"] == "0"]
            anomalies = [float(r["score"]) for r in selected.values() if r["label"] == "1"]
            auc = mean(float(a > n) + 0.5 * (a == n) for a in anomalies for n in normals)
            assert math.isclose(row["image_auroc"], auc) and 0 <= row["pixel_auroc_128"] <= 1
            assert all(
                int(r["decision"]) == int(float(r["score"]) > row["threshold"])
                for r in selected.values()
            )
            observations[variant] = selected
            grouped[variant].append(row)
        full, trimmed = (observations[key] for key in ("full-r64", "tailcut-r64"))
        validations.append(
            dict(
                seed=seed,
                images=len(full),
                identical_scores=sum(full[i]["score"] == trimmed[i]["score"] for i in full),
                identical_heatmaps=sum(
                    full[i]["heatmap_sha256"] == trimmed[i]["heatmap_sha256"] for i in full
                ),
                identical_decisions=sum(
                    full[i]["decision"] == trimmed[i]["decision"] for i in full
                ),
                same_threshold=grouped["full-r64"][-1]["threshold"]
                == grouped["tailcut-r64"][-1]["threshold"],
            )
        )
    dump_csv(root / "validation.csv", validations)
    summary = []
    for variant, runs in grouped.items():
        base = grouped["bank-10pct" if variant.startswith("bank") else "full-r64"]
        result = dict(
            variant=variant,
            seeds=len(runs),
            images_per_seed=83,
            backbone_mib=runs[0]["backbone_bytes"] / 2**20,
            reference_kib=runs[0]["feature_bytes"] / 1024,
        )
        for key in metrics:
            result[key] = median(r[key] for r in runs)
        for key in ("image_auroc", "pixel_auroc_128"):
            result[key] = mean(r[key] for r in runs)
        for q in (50, 95):
            key = f"e2e_ms_p{q}"
            result[f"p{q}_reduction_pct"] = 100 * (1 - result[key] / median(r[key] for r in base))
            reductions = [100 * (1 - r[key] / b[key]) for r, b in zip(runs, base, strict=True)]
            result[f"p{q}_seed_reduction_min_pct"] = min(reductions)
            result[f"p{q}_seed_reduction_max_pct"] = max(reductions)
        summary.append(result)
    dump_csv(root / "comparison.csv", summary)
    print(json.dumps(validations))
    for row in summary:
        print(
            row["variant"],
            *(
                round(float(v), 3)
                for k, v in row.items()
                if k not in ("variant", "seeds", "images_per_seed")
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--shots", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    summarize(args.root, args.seeds, args.shots)

"""Summarize class-balanced AUROCs and within-split effects for the two RQ1 protocols."""

import argparse
import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from edgead.data import DEFAULT_CATEGORIES, DEFAULT_SEEDS, DEFAULT_SHOTS


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def statistics(values):
    return mean(values), stdev(values) if len(values) > 1 else None


def summarize(root):
    summary, comparisons = [], []
    for side in (112, 224):
        seeds = DEFAULT_SEEDS if side == 224 else (11,)
        ranks = (8, 16, 32, 64) if side == 224 else (8, 16, 32)
        variants = [f"rank-{rank}" for rank in ranks] + [
            "bank-0.025", "bank-0.05", "bank-0.1", "bank-0.25"
        ]
        expected = set(product(DEFAULT_CATEGORIES, DEFAULT_SHOTS, seeds, variants))
        records = {}
        splits = defaultdict(set)
        with (root / f"runs-{side}.csv").open() as file:
            for row in csv.DictReader(file):
                shot, seed = int(row["shots"]), int(row["seed"])
                variant = f"rank-{row['rank']}" if row["rank"] else f"bank-{row['coreset']}"
                key = row["category"], shot, seed, variant
                if key in records or key not in expected or int(row["resolution"]) != side:
                    raise ValueError(f"Unexpected or duplicate {side}px row: {key}")
                records[key] = row
                splits[key[:3]].add((row["split_id"], row["images"], row["anomalies"]))
        if records.keys() != expected or any(len(v) != 1 for v in splits.values()):
            raise ValueError(f"Incomplete or unpaired {side}px matrix")
        contrasts = [("rank-32", "rank-8"), ("bank-0.1", "bank-0.025"), ("bank-0.25", "bank-0.025")]
        if side == 224:
            contrasts.insert(0, ("rank-64", "rank-16"))
        for shot in DEFAULT_SHOTS:
            macros = {}
            for variant in variants:
                result = dict(resolution=side, shots=shot, variant=variant,
                              categories=len(DEFAULT_CATEGORIES), seeds=len(seeds))
                for metric in ("image_auroc", "pixel_auroc_128"):
                    values = []
                    for seed in seeds:
                        scores = [float(records[cat, shot, seed, variant][metric])
                                  for cat in DEFAULT_CATEGORIES]
                        if not all(math.isfinite(x) and 0 <= x <= 1 for x in scores):
                            raise ValueError(f"Invalid {metric} for {shot}-shot {variant}")
                        values.append(mean(scores))
                    macros[variant, metric] = values
                    result[metric], result[metric + "_seed_sd"] = statistics(values)
                summary.append(result)
            for base, compressed in contrasts:
                result = dict(resolution=side, shots=shot, reference=base, compressed=compressed)
                for metric in ("image_auroc", "pixel_auroc_128"):
                    deltas = [c - b for c, b in zip(macros[compressed, metric],
                                                   macros[base, metric], strict=True)]
                    result[metric + "_delta"], result[metric + "_delta_seed_sd"] = statistics(deltas)
                comparisons.append(result)
    write_csv(root / "summary.csv", summary)
    write_csv(root / "paired.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)

"""Combine three audited Pi bottle runs, checking their nested splits and paired test images."""

import argparse
import csv
import json
from pathlib import Path

from .summarize import VARIANTS, dump_csv


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def compare_shots(folders, out):
    rows = []
    previous_fit = {}
    calibration = {}
    reference_images = {}
    for shot, folder in zip((1, 2, 4), folders, strict=True):
        for seed in (11, 22, 33):
            run = json.loads((folder / f"seed-{seed}.json").read_text())
            fit = run["fit"]
            prefix = previous_fit.get(seed, [])
            if len(fit) != shot or fit[:len(prefix)] != prefix:
                raise ValueError(f"Unexpected nested training split in {folder}, seed {seed}")
            previous_fit[seed] = fit
            if calibration.setdefault(seed, run["calibration"]) != run["calibration"]:
                raise ValueError(f"Different calibration split in {folder}, seed {seed}")

            images = read_csv(folder / f"seed-{seed}-images.csv")
            by_image = [(r["image"], r["label"], r["variant"], r["position"]) for r in images]
            if reference_images.setdefault(seed, by_image) != by_image:
                raise ValueError(f"Different test cases or ordering in {folder}, seed {seed}")

        comparison = read_csv(folder / "comparison.csv")
        if [r["variant"] for r in comparison] != list(VARIANTS):
            raise ValueError(f"Unexpected variants in {folder}")
        rows.extend({"shots": shot, **row} for row in comparison)
    dump_csv(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot-1", type=Path, required=True)
    parser.add_argument("--shot-2", type=Path, required=True)
    parser.add_argument("--shot-4", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare_shots((args.shot_1, args.shot_2, args.shot_4), args.out)

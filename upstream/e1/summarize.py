"""Audit coverage and calculate equal-category, equal-seed macro AUROC for E1."""

import argparse
import csv
import json
import math
import statistics
import time
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from layout import ROOT

CATEGORIES = ("bottle", "screw", "metal_nut", "capsule")
SEEDS = (11, 22, 33)
SHOTS = (1, 2, 4)
METHODS = (("patchcore", 224), ("subspacead", 336), ("subspacead", 672))


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with NamedTemporaryFile(mode="w", dir=path.parent, newline="", delete=False) as f:
        temp = Path(f.name)
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def make_rows():
    table = []
    for shot in SHOTS:
        for seed in SEEDS:
            path = ROOT / "splits" / f"shot-{shot}" / f"seed-{seed}" / "split.json"
            split = json.loads(path.read_text())["splits"]
            assert {r["category"] for r in split} == set(CATEGORIES)
            patch_csv = ROOT / "patchcore" / "runs" / f"shot-{shot}-seed-{seed}" / "results.csv"
            patch = {r["Row Names"]: r for r in read(patch_csv)} if patch_csv.exists() else {}
            for category in CATEGORIES:
                sample = next(s for s in split if s["category"] == category)
                assert (
                    len(set(sample["fit_files"])) == shot and len(sample["calibration_files"]) == 8
                )
                assert set(sample["fit_files"]).isdisjoint(sample["calibration_files"])
                test = sample["test_images"]
                assert (
                    len(set(test))
                    == {"bottle": 83, "screw": 160, "metal_nut": 115, "capsule": 132}[category]
                )
                for method, res in METHODS:
                    group = f"{category}-shot-{shot}-seed-{seed}"
                    if method == "patchcore":
                        if not patch:
                            continue
                        item = patch["mvtec_" + category]
                        src = patch_csv
                        ia = float(item["instance_auroc"])
                        pa = float(item["full_pixel_auroc"])
                    else:
                        folder = ROOT / "subspacead" / str(res) / group
                        if not folder.is_dir():
                            continue
                        (src,) = folder.rglob("benchmark_results.csv")
                        (item,) = read(src)
                        assert item["Category"] == category and int(item["Seed"]) == seed
                        ia = float(item["Image AUROC"])
                        pa = float(item["Pixel AUROC"])
                    assert math.isfinite(ia) and 0 <= ia <= 1 and math.isfinite(pa) and 0 <= pa <= 1
                    table.append(
                        dict(
                            method=method,
                            input_px=res,
                            category=category,
                            shots=shot,
                            seed=seed,
                            test_images=len(test),
                            normal_images=sum("/good/" in p for p in test),
                            image_auroc=ia,
                            pixel_auroc=pa,
                            split=str(path.relative_to(ROOT)),
                            official_csv=str(src.relative_to(ROOT)),
                        )
                    )
    return table


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--progress", action="store_true", help="Count completed measurements once")
    mode.add_argument(
        "--watch", action="store_true", help="Write E1-status.json until the matrix is complete"
    )
    mode.add_argument(
        "--from-runs", type=Path, help="Rebuild the summary from an archived E1-runs.csv"
    )
    args = parser.parse_args()
    if args.from_runs:
        rows = read(args.from_runs)
        for r in rows:
            for k in ("input_px", "shots", "seed", "test_images", "normal_images"):
                r[k] = int(r[k])
            for k in ("image_auroc", "pixel_auroc"):
                r[k] = float(r[k])
    else:
        while True:
            rows = make_rows()
            counts = {
                f"{m}_{r}": sum(x["method"] == m and x["input_px"] == r for x in rows)
                for m, r in METHODS
            }
            print("completed", counts, flush=True)
            if args.progress:
                return
            if args.watch:
                status = dict(
                    updated=datetime.now().astimezone().isoformat(timespec="seconds"),
                    completed=len(rows),
                    planned=108,
                    completed_by_configuration=counts,
                )
                with NamedTemporaryFile(mode="w", dir=ROOT, delete=False) as f:
                    json.dump(status, f, indent=2)
                Path(f.name).replace(ROOT / "E1-status.json")
            if not args.watch or len(rows) == 108:
                break
            time.sleep(15)
    assert len(rows) == 108
    assert (
        len({(r["method"], r["input_px"], r["category"], r["shots"], r["seed"]) for r in rows})
        == 108
    )
    summary = []
    for method, res in METHODS:
        for shot in SHOTS:
            s = [x for x in rows if (x["method"], x["input_px"], x["shots"]) == (method, res, shot)]
            assert len(s) == 12
            agg = dict(
                method=method,
                input_px=res,
                shots=shot,
                categories=4,
                seeds=3,
                unique_test_images=490,
            )
            for key in ("image_auroc", "pixel_auroc"):
                values = [statistics.mean(x[key] for x in s if x["seed"] == seed) for seed in SEEDS]
                agg[key + "_mean"] = statistics.mean(values)
                agg[key + "_seed_sd"] = statistics.stdev(values)
            summary.append(agg)
    if not args.from_runs:
        write(ROOT / "E1-runs.csv", rows)
    output = args.from_runs.parent if args.from_runs else ROOT
    write(output / "E1-summary.csv", summary)
    for r in summary:
        print(
            r["method"],
            r["input_px"],
            r["shots"],
            round(r["image_auroc_mean"], 4),
            round(r["pixel_auroc_mean"], 4),
        )


if __name__ == "__main__":
    main()

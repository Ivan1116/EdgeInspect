"""Summarize the paired three-seed Pi 4B and desktop CPU experiment."""

import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--splits", type=Path, help="Optionally check the shared E1 split manifests")
args = parser.parse_args()
root = args.root
seeds = (11, 22, 33)
boards = ("pi4b", "desktop")
methods = ("patchcore", "subspace")
sizes = (224, 336)
paired = {}
expected = set(itertools.product(methods, sizes, seeds))
fields = (
    "inference_p50_ms",
    "inference_p95_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "throughput_img_per_s",
    "backbone_p50_ms",
    "decode_p50_ms",
    "scoring_p50_ms",
    "postprocess_p50_ms",
)
for board in boards:
    rows = json.loads((root / board / "runs.json").read_text())
    keyed = {(r["method"], r["resolution"], r["seed"]): r for r in rows}
    assert len(rows) == len(keyed) == 12 and keyed.keys() == expected
    for (method, res, seed), r in keyed.items():
        assert (
            r["test_count"] == 83 and r["test_normal_count"] == 20 and r["test_defect_count"] == 63
        )
        assert r["test_scope"] == "full" and r["shots"] == 2 and r["warmup"] == 3
        assert r["category"] == "bottle" and r["device"] == "cpu" and r["data_mode"] == "mvtec"
        assert r["experiments"] == ["E6"] and r["pixel_auroc"] is None
        hw = r["hardware_details"]
        assert hw["batch_size"] == 1 and hw["threads"] == 4
        assert hw["architecture"] == ("aarch64" if board == "pi4b" else "x86_64")
        assert r["backbone"] == {"patchcore": "resnet18", "subspace": "dinov2-small"}[method]
        assert r["actual_rank"] == 64 if method == "subspace" else r["coreset"] == 0.1
        assert r["peak_rss_bytes"] >= r["baseline_rss_bytes"] > 0
        for f in fields:
            assert math.isfinite(r[f]) and r[f] > 0
        for q in (50, 95):
            assert r[f"e2e_p{q}_ms"] >= r[f"inference_p{q}_ms"]
    paired[board] = keyed

for key in expected:
    left, right = (paired[board][key] for board in boards)
    assert (
        left["hardware_details"]["torch"].split("+")[0]
        == right["hardware_details"]["torch"].split("+")[0]
    )
    for f in (
        "dataset_fingerprint",
        "fit_files",
        "calibration_files",
        "model_bytes",
        "feature_bytes",
        "actual_rank",
        "actual_coreset_size",
    ):
        assert left[f] == right[f], (key, f)
    if args.splits:
        split_file = args.splits / "shot-2" / f"seed-{key[2]}" / "split.json"
        entry = next(
            s for s in json.loads(split_file.read_text())["splits"] if s["category"] == "bottle"
        )
        assert (
            left["fit_files"] == entry["fit_files"]
            and left["calibration_files"] == entry["calibration_files"]
        )
for f in ("revision.txt", "dataset.sha256", "weights.sha256"):
    assert (root / "pi4b" / f).read_bytes() == (root / "desktop" / f).read_bytes()
pi_thermal = list(csv.DictReader((root / "pi4b" / "thermal.csv").open()))
temps = [float(s["temperature"].split("=")[1].split("'")[0]) for s in pi_thermal]
print(
    "Pi samples:",
    len(temps),
    "min/max C:",
    min(temps),
    max(temps),
    "throttle flags:",
    {s["throttled"] for s in pi_thermal},
)

summary = []
for board, method, res in itertools.product(boards, methods, sizes):
    selected = [paired[board][method, res, seed] for seed in seeds]
    aggregate = {f: statistics.median(r[f] for r in selected) for f in fields}
    memory = [r["peak_rss_bytes"] / (2**20) for r in selected]
    summary.append(
        dict(
            board=board,
            method=method,
            resolution_px=res,
            seeds=3,
            images_per_seed=83,
            **aggregate,
            max_peak_rss_mib=max(memory),
            min_peak_rss_mib=min(memory),
        )
    )
with (root / "comparison.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=summary[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
for r in summary:
    print(
        r["board"],
        r["method"],
        r["resolution_px"],
        *(round(r[f], 2) for f in (*fields[:5], "max_peak_rss_mib", "min_peak_rss_mib")),
    )
for m, res in itertools.product(methods, sizes):
    pi, pc = [
        next(r for r in summary if (r["board"], r["method"], r["resolution_px"]) == (b, m, res))
        for b in boards
    ]
    print("ratio of Pi/desktop E2E P50", m, res, pi["e2e_p50_ms"] / pc["e2e_p50_ms"])

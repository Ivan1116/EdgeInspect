"""Aggregate compatible benchmark runs and report non-dominated configurations."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import statistics
from tempfile import NamedTemporaryFile


CONFIG_FIELDS = ("method", "backbone", "resolution", "rank", "coreset")
METRICS = (
    "image_auroc", "pixel_auroc", "defect_recall", "false_positive_rate",
    "inference_p50_ms", "inference_p95_ms", "e2e_p50_ms", "e2e_p95_ms",
    "peak_rss_bytes", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes",
    "model_bytes", "feature_bytes", "backbone_p50_ms", "scoring_p50_ms",
    "postprocess_p50_ms", "decode_p50_ms", "throughput_img_per_s",
)
COHORT_FIELDS = (
    "data_mode", "hardware", "device", "suite", "shots", "test_scope",
    "max_test_per_label", "pixel_grid", "calibration_quantile", "warmup",
    "baseline_scope", "protocol_version",
)


def _average(values):
    observed = [value for value in values if value is not None]
    return statistics.fmean(observed) if observed else None


def _macro_metric(rows, metric):
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row.get(metric))
    return _average(_average(values) for values in by_category.values())


def _seed_deviation(rows, metric):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
    means = [_macro_metric(seed_rows, metric) for seed_rows in by_seed.values()]
    observed = [mean for mean in means if mean is not None]
    return statistics.stdev(observed) if len(observed) >= 2 else None


def _dominates(candidate, comparison):
    return all(a >= b for a, b in zip(candidate, comparison)) and any(
        a > b for a, b in zip(candidate, comparison)
    )


def _objective(row):
    if any(row[key] is None for key in ("image_auroc", "e2e_p95_ms", "peak_rss_bytes")):
        return None
    values = [
        row["image_auroc"], -row["e2e_p95_ms"], -row["peak_rss_bytes"],
    ]
    if row["pixel_grid"] is not None:
        if row["pixel_auroc"] is None:
            return None
        values.append(row["pixel_auroc"])
    return values


def pareto_rows(rows):
    """Compare only configurations sharing hardware, protocol, and draw coverage."""
    grouped = defaultdict(list)
    for row in rows:
        details = row.get("hardware_details", {})
        machine = tuple(details.get(field) for field in (
            "platform", "architecture", "processor", "board", "accelerator", "threads", "torch"
        ))
        key = (
            tuple(row.get(field) for field in COHORT_FIELDS),
            machine,
            len(row.get("calibration_files", ())),
            tuple(row.get(field) for field in CONFIG_FIELDS),
        )
        grouped[key].append(row)

    comparisons = defaultdict(list)
    for (cohort, machine, calibration_count, config), inputs in grouped.items():
        coverage = tuple(sorted(
            (row["category"], row["seed"], row.get("dataset_fingerprint", "")) for row in inputs
        ))
        metrics = {metric: _macro_metric(inputs, metric) for metric in METRICS}
        aggregate = {
            **dict(zip(COHORT_FIELDS, cohort)),
            **dict(zip(CONFIG_FIELDS, config)),
            **metrics,
            "hardware_details": inputs[0].get("hardware_details"),
            "calibration_count": calibration_count,
            "runs": len(inputs),
            "categories": sorted({row["category"] for row in inputs}),
            "seeds": sorted({row["seed"] for row in inputs}),
            "experiments": sorted({name for row in inputs for name in row.get("experiments", [])}),
            "image_auroc_seed_std": _seed_deviation(inputs, "image_auroc"),
            "pixel_auroc_seed_std": _seed_deviation(inputs, "pixel_auroc"),
        }
        comparisons[(cohort, machine, calibration_count, coverage)].append(aggregate)

    points = []
    for index, candidates in enumerate(comparisons.values(), start=1):
        objectives = [_objective(row) for row in candidates]
        for row, objective in zip(candidates, objectives):
            row["comparison_group"] = index
            row["compared_configurations"] = len(candidates)
            row["pareto"] = (
                objective is not None
                and not any(
                    other is not None and _dominates(other, objective) for other in objectives
                )
            )
            points.append(row)
    return points


def _atomic_text(path, content):
    target = Path(path)
    buffer = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=target.parent,
                                prefix=f".{target.name}-", delete=False) as handle:
            buffer = Path(handle.name)
            handle.write(content)
        buffer.replace(target)
    finally:
        if buffer is not None:
            buffer.unlink(missing_ok=True)


def _write_json(path, rows):
    _atomic_text(path, json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _write_csv(path, rows):
    buffer = io.StringIO(newline="")
    fields = list(dict.fromkeys(field for row in rows for field in row))
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({
            key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
            for key, value in row.items()
        })
    _atomic_text(path, buffer.getvalue())


def write_rows(rows, out):
    """Publish completed rows atomically so dashboard readers see valid JSON."""
    _write_json(Path(out) / "runs.json", rows)


def _summary(rows, points):
    modes = ", ".join(sorted({row["data_mode"] for row in rows}))
    lines = [
        "# Few-shot edge anomaly benchmark",
        "",
        f"{len(rows)} measured runs. Data modes present: {modes}.",
        "",
        "Pareto comparisons use the same dataset mode, hardware, shot count, calibration protocol, "
        "pixel grid, and category/seed coverage. Objectives maximize image AUROC and pixel AUROC "
        "(when collected) and minimize P95 end-to-end latency and peak process RSS.",
        "",
        "Table values are category macro averages. Standard deviations across seed macro averages "
        "are available in the Pareto CSV. The sample size and timing scope are in the run records.",
        "",
        "Limited test runs use a deterministic subset balanced across defect types where possible. "
        "A numbered pixel grid means masks and heatmaps were evaluated at that square resolution. "
        "A single-configuration group has no matched comparison.",
        "",
        "| Group | Hardware | Data | Shots | Configuration | Image AUROC | Pixel AUROC | P95 E2E (ms) | Peak RSS (MiB) |",
        "|---:|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in points:
        if not row["pareto"]:
            continue
        parameter = (
            f"rank {row['rank']}" if row["rank"] is not None else f"coreset {row['coreset']:g}"
        )
        image = f"{row['image_auroc']:.4f}"
        pixel = f"{row['pixel_auroc']:.4f}" if row["pixel_auroc"] is not None else "–"
        lines.append(
            f"| {row['comparison_group']} | {row['hardware']} | {row['data_mode']} | "
            f"{row['shots']} | {row['method']}/{row['backbone']}, "
            f"{row['resolution']}px, {parameter} | {image} | {pixel} | "
            f"{row['e2e_p95_ms']:.2f} | {row['peak_rss_bytes'] / 1024**2:.2f} |"
        )
    return "\n".join(lines) + "\n"


def write_reports(rows, out, plot=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    points = pareto_rows(rows)
    write_rows(rows, out)
    _write_csv(out / "runs.csv", rows)
    _write_json(out / "pareto.json", points)
    _write_csv(out / "pareto.csv", points)
    _atomic_text(out / "summary.md", _summary(rows, points))
    if plot:
        from .plot_results import plot_pareto

        plot_pareto(points, out / "pareto.png")
    return points


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--experiments", nargs="+",
                        help="Aggregate only runs with at least one selected experiment tag.")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    by_id = {}
    for path in args.inputs:
        for row in json.loads(path.read_text(encoding="utf-8")):
            run_id = row["run_id"]
            if run_id in by_id:
                previous = by_id[run_id]
                row["experiments"] = sorted(set(previous["experiments"]) | set(row["experiments"]))
            by_id[run_id] = row
    if not by_id:
        parser.error("No completed benchmark rows were found.")
    rows = list(by_id.values())
    if args.experiments:
        selected = set(args.experiments)
        rows = [row for row in rows if selected.intersection(row["experiments"])]
        if not rows:
            parser.error("No runs matched the selected experiment tags.")
        if any(path.resolve() == (args.out / "runs.json").resolve() for path in args.inputs):
            parser.error("Filtered reports need a different output directory to preserve the input.")
    points = write_reports(rows, args.out, plot=args.plot)
    print(f"Saved {len(rows)} runs and {len(points)} comparison points in {args.out}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

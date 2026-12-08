"""Render benchmark Pareto facets from a generated report or raw runs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from textwrap import fill


METRIC_LABELS = {"image_auroc": "Image AUROC", "pixel_auroc": "Pixel AUROC"}
METHOD_STYLES = {
    "subspace": ("SubspaceAD", "o", "#176A95"),
    "patchcore": ("PatchCore", "s", "#B64E28"),
}
DATA_LABELS = {"mvtec": "MVTec AD", "synthetic": "Synthetic demo"}
MIB = 1 << 20


def _plottable(row, metric):
    values = (row.get(metric), row.get("e2e_p95_ms"), row.get("peak_rss_bytes"))
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
        return False
    quality, latency, memory = values
    return 0 <= quality <= 1 and latency > 0 and memory > 0


def _facet_heading(group, row):
    data = DATA_LABELS.get(row.get("data_mode"), "Unspecified data")
    if row.get("test_scope") == "full":
        scope = "full test split"
    elif row.get("test_scope") == "limited":
        cap = row.get("max_test_per_label")
        scope = f"limited test (≤{cap}/label)" if cap else "limited test"
    else:
        scope = "unspecified test split"

    setting = " · ".join(str(value) for value in (
        f"{row['shots']}-shot" if row.get("shots") is not None else None,
        row.get("suite"), row.get("hardware"), row.get("device"),
    ) if value is not None)
    categories = ", ".join(row.get("categories") or [])
    seed_count = len(row.get("seeds") or [])
    coverage = [categories, f"{seed_count} {'seed' if seed_count == 1 else 'seeds'}", f"Group {group}"]
    if row.get("compared_configurations") == 1:
        coverage.append("one configuration")
    detail = " · ".join(value for value in coverage if value)
    return f"{data} · {scope}\n{fill(setting, width=52)}\n{fill(detail, width=52)}"


def _facet_sort(item):
    group, rows = item
    row = rows[0]
    return (
        row.get("data_mode") or "", row.get("test_scope") or "", row.get("suite") or "",
        row.get("hardware") or "", row.get("device") or "", row.get("shots") or 0, str(group),
    )


def _method_style(method):
    return METHOD_STYLES.get(method, (str(method).replace("_", " "), "D", "#596B78"))


def _on_frontier(row):
    return row.get("compared_configurations") != 1 and bool(row.get("pareto"))


def plot_pareto(points, target, metric="image_auroc") -> Path:
    """Write one PNG with separate axes for each comparable set of configurations."""
    if metric not in METRIC_LABELS:
        raise ValueError(f"Unknown AUROC metric: {metric}")
    groups = defaultdict(list)
    skipped = 0
    for row in points:
        if not isinstance(row, dict):
            raise ValueError("Each Pareto row must be a JSON object.")
        if not _plottable(row, metric):
            skipped += 1
            continue
        if "comparison_group" not in row:
            raise ValueError("Pareto rows require comparison_group. Use --runs for raw benchmark rows.")
        groups[row["comparison_group"]].append(row)
    if not groups:
        raise ValueError(f"No rows contain valid {METRIC_LABELS[metric]}, latency, and RSS measurements.")

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    visible = [row for rows in groups.values() for row in rows]
    methods = sorted({row.get("method", "Unknown method") for row in visible})
    memory = [row["peak_rss_bytes"] / MIB for row in visible]
    low_memory, high_memory = min(memory), max(memory)
    reference_memory = [high_memory]
    if high_memory - low_memory >= max(1, 0.01 * high_memory):
        reference_memory.insert(0, low_memory)
    use_log = max(row["e2e_p95_ms"] for row in visible) >= 15 * min(
        row["e2e_p95_ms"] for row in visible
    )

    def marker_area(memory_mib):
        return 26 + 138 * memory_mib / high_memory

    columns = min(3, len(groups))
    nrows = math.ceil(len(groups) / columns)
    figure = Figure(
        figsize=(max(6.4, 5.0 * columns), 3.8 * nrows + 1.5),
        layout="constrained",
        facecolor="white",
    )
    FigureCanvasAgg(figure)
    figure.get_layout_engine().set(w_pad=0.14, h_pad=0.09)
    axes = figure.subplots(nrows, columns, sharey=True, squeeze=False)
    title = "Few-shot anomaly detection trade-offs"
    if skipped:
        title += f"\n{skipped} configurations omitted because a chart metric was unavailable"
    figure.suptitle(title, fontsize=16, fontweight="semibold", color="#172835")

    for ax, (group, rows) in zip(axes.flat, sorted(groups.items(), key=_facet_sort)):
        for row in sorted(rows, key=lambda item: (_on_frontier(item), -item["peak_rss_bytes"])):
            _, shape, color = _method_style(row.get("method", "Unknown method"))
            ax.scatter(
                row["e2e_p95_ms"], row[metric], s=marker_area(row["peak_rss_bytes"] / MIB),
                marker=shape, facecolors=color if _on_frontier(row) else "none", edgecolors=color,
                alpha=0.88, linewidths=1.35, zorder=3,
            )
        ax.set_title(_facet_heading(group, rows[0]), loc="left", fontsize=10, color="#172835", pad=10)
        ax.set_xlabel(f"P95 end-to-end latency (ms{' · log scale' if use_log else ''})", fontsize=9)
        ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
        if use_log:
            ax.set_xscale("log")
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
        ax.grid(color="#DBE3E9", linewidth=0.65, zorder=0)
        ax.tick_params(labelsize=9, length=3, color="#9AA9B4", labelleft=True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#AEBBC5")
        ax.margins(x=0.18)

    low_quality = min(row[metric] for row in visible)
    high_quality = max(row[metric] for row in visible)
    padding = max(0.035, (high_quality - low_quality) * 0.13)
    axes.flat[0].set_ylim(max(0, low_quality - padding), min(1.015, high_quality + padding))
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)

    def legend_marker(label, shape, color, area=49, filled=True):
        return Line2D([], [], linestyle="none", marker=shape, markeredgecolor=color,
                      markerfacecolor=color if filled else "none", markersize=math.sqrt(area), label=label)

    legend = [legend_marker(*_method_style(method)) for method in methods]
    if any(_on_frontier(row) for row in visible):
        legend.append(legend_marker("On Pareto frontier", "o", "#526574"))
    if any(not _on_frontier(row) for row in visible):
        legend.append(legend_marker("Other / only configuration", "o", "#526574", filled=False))
    legend.extend(legend_marker(f"{value:,.1f} MiB RSS", "o", "#526574", marker_area(value))
                  for value in reference_memory)
    figure.legend(
        handles=legend, loc="outside lower center", ncols=min(3 if columns == 1 else 4, len(legend)),
        frameon=False, fontsize=9, title="Fill marks Pareto status · Size shows peak process RSS",
    )
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=170, format="png")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pareto", type=Path, help="Path to an aggregated pareto.json")
    source.add_argument("--runs", type=Path, help="Path to raw benchmark runs.json")
    parser.add_argument("--out", type=Path, required=True, help="Output PNG file")
    parser.add_argument("--metric", choices=METRIC_LABELS, default="image_auroc")
    args = parser.parse_args(argv)
    if args.out.suffix.lower() != ".png":
        parser.error("--out must end in .png.")
    try:
        rows = json.loads((args.pareto or args.runs).read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("Expected a JSON array of benchmark rows.")
        if args.runs:
            from edgead.report import pareto_rows

            rows = pareto_rows(rows)
        target = plot_pareto(rows, args.out, args.metric)
    except ImportError:
        parser.error("Install the optional plotting dependency with python -m pip install 'matplotlib>=3.7'.")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {target}")


if __name__ == "__main__":
    main()

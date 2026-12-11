"""Plot the paired Pi and desktop latency and RSS summary."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
root = parser.parse_args().root
with (root / "comparison.csv").open() as f:
    rows = {(r["board"], r["method"], int(r["resolution_px"])): r for r in csv.DictReader(f)}
order = [("patchcore", 224), ("patchcore", 336), ("subspace", 224), ("subspace", 336)]
labels = ["PatchCore · 224 px", "PatchCore · 336 px", "SubspaceAD · 224 px", "SubspaceAD · 336 px"]
boards = [("pi4b", "Raspberry Pi 4B", "#155e75"), ("desktop", "Core i7-14700 (WSL2)", "#bd5b1c")]
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
fig.subplots_adjust(left=0.20, right=0.97, top=0.75, bottom=0.22, wspace=0.2)
fig.suptitle(
    "Batch-one CPU inference on MVTec AD bottle",
    x=0.03,
    y=0.98,
    ha="left",
    fontsize=16,
    fontweight="semibold",
)
fig.legend(
    handles=[Patch(color=color, label=name) for _, name, color in boards],
    loc="upper left",
    bbox_to_anchor=(0.025, 0.91),
    frameon=False,
    ncols=2,
    fontsize=10,
)
for ax, metric, title in zip(
    axs,
    ["e2e_p95_ms", "max_peak_rss_mib"],
    ["P95 end-to-end latency (ms)", "Peak process RSS (MiB)"],
):
    series = []
    for j, (board, _, color) in enumerate(boards):
        vals = [float(rows[board, m, s][metric]) for m, s in order]
        series.extend(vals)
        bars = ax.barh(
            [i + (-0.19 if j == 0 else 0.19) for i in range(4)], vals, height=0.31, color=color
        )
        ax.bar_label(bars, labels=[f"{v:,.0f}" for v in vals], padding=3, fontsize=9)
    ax.set_xlim(0, max(series) * 1.21)
    ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
axs[0].set_yticks(range(4), labels)
axs[0].invert_yaxis()
fig.text(
    0.03,
    0.055,
    "2-shot · 3 seeds · 83 images per run · 4 CPU threads. Latency includes file read and decode.\nLatency is the median of three run-level P95s. RSS is the largest worker peak across seeds, including fit and inference.",
    fontsize=9,
    color="#374151",
)
fig.savefig(root / "latency-memory.png", dpi=180, facecolor="white")

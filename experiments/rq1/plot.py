"""Plot the four-class quality results from the 224 px protocol."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root):
    with (root / "summary.csv").open() as file:
        rows = {(int(r["shots"]), r["variant"]): r for r in csv.DictReader(file)
                if r["resolution"] == "224"}
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.7), sharex="col", sharey="row")
    groups = [
        ("SubspaceAD · DINOv2 Small", "PCA rank", ["8", "16", "32", "64"], "rank-"),
        ("PatchCore · ResNet18", "Memory bank retained", ["0.025", "0.05", "0.1", "0.25"], "bank-"),
    ]
    styles = [(1, "o", "#176697"), (2, "s", "#bd5c12"), (4, "^", "#16745d")]
    for col, (title, label, settings, prefix) in enumerate(groups):
        axes[0, col].set_title(title, fontsize=12, pad=10)
        for row, metric in enumerate(("image_auroc", "pixel_auroc_128")):
            ax = axes[row, col]
            for shot, marker, color in styles:
                series = [rows[shot, prefix + setting] for setting in settings]
                x = [i + {1: -0.045, 2: 0, 4: 0.045}[shot] for i in range(len(settings))]
                ax.errorbar(x, [100 * float(r[metric]) for r in series],
                            yerr=[100 * float(r[metric + "_seed_sd"]) for r in series],
                            color=color, marker=marker, lw=1.5, ms=4, capsize=2.5, label=f"{shot}-shot")
            ax.grid(axis="y", alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(-0.25, len(settings) - 0.75)
        labels = settings if col == 0 else ["2.5%", "5%", "10%", "25%"]
        axes[1, col].set_xticks(range(len(settings)), labels)
        axes[1, col].set_xlabel(label)
    axes[0, 0].set_ylabel("Image AUROC (%)")
    axes[1, 0].set_ylabel("Pixel AUROC (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               frameon=False, ncol=3)
    fig.text(0.5, 0.018, "490 test images · four-class macro mean · bars show ±1 SD across three seeds",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.055, 1, 0.94))
    fig.savefig(root / "quality-224.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)

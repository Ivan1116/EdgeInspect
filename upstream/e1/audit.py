"""Independently check the exported E1 results against dataset symlinks and raw official CSVs."""

import csv
import itertools
import json
from decimal import Decimal
from pathlib import Path
from statistics import stdev

from layout import ROOT as root


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


matrix = records(root / "E1-runs.csv")
summary = records(root / "E1-summary.csv")
bad = lambda x: abs(x) > Decimal("1e-14")
tested = {}
for split in root.glob("splits/*/*/split.json"):
    manifest = json.loads(split.read_text())
    data = Path(manifest["source"])
    for item in manifest["splits"]:
        c = item["category"]
        s = item["shots"]
        seed = item["seed"]
        f = {p.resolve() for p in (split.parent / c / "train/good").glob("*.png")}
        assert f == {(data / name).resolve() for name in item["fit_files"]} and len(f) == s
        assert len(item["calibration_files"]) == 8 and f.isdisjoint(
            (data / n).resolve() for n in item["calibration_files"]
        )
        predicted = {p.resolve() for p in (split.parent / c / "test").glob("*/*.png")}
        intended = {(data / name).resolve() for name in item["test_images"]}
        assert predicted == intended and all(p.is_file() for p in predicted)
        masks = {p.resolve() for p in (split.parent / c / "ground_truth").glob("*/*.png")}
        assert masks == {(data / n).resolve() for n in item["test_masks"] if n is not None}
        assert all(p.is_file() for p in masks)
        assert len(masks) == sum(p.parent.name != "good" for p in predicted)
        tested.setdefault(c, predicted)
        assert tested[c] == predicted
configs = [("patchcore", "224"), ("subspacead", "336"), ("subspacead", "672")]
shots = ("1", "2", "4")
seeds = ("11", "22", "33")
expected = set(
    (m, z, c, s, n) for (m, z), c, s, n in itertools.product(configs, tested, shots, seeds)
)
keys = [(r["method"], r["input_px"], r["category"], r["shots"], r["seed"]) for r in matrix]
assert set(keys) == expected and len(keys) == len(expected) == 108
assert sum(map(len, tested.values())) == 490 and len(summary) == 9
for row in matrix:
    cat = row["category"]
    source = records(root / row["official_csv"])
    if row["method"] == "patchcore":
        (original,) = [r for r in source if r["Row Names"] == "mvtec_" + cat]
        img, pix = original["instance_auroc"], original["full_pixel_auroc"]
    else:
        (original,) = source
        assert original["Category"] == cat and original["Seed"] == row["seed"]
        img, pix = original["Image AUROC"], original["Pixel AUROC"]
    assert Decimal(img) == Decimal(row["image_auroc"]) and Decimal(pix) == Decimal(
        row["pixel_auroc"]
    )
    assert len(tested[cat]) == int(row["test_images"])
for a in summary:
    group = [r for r in matrix if all(r[k] == a[k] for k in ["method", "input_px", "shots"])]
    assert len(group) == 12
    for key in ("image_auroc", "pixel_auroc"):
        flat = sum(Decimal(r[key]) for r in group) / 12
        means = [sum(Decimal(r[key]) for r in group if r["seed"] == seed) / 4 for seed in seeds]
        assert not bad(flat - Decimal(a[key + "_mean"]))
        assert not bad(stdev(means) - Decimal(a[key + "_seed_sd"]))
print("Audit passed: 108 unique rows, 36 common splits, 490 unique test images, 9 summaries.")

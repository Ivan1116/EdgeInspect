"""Measure the effect of feature compression on shared few-shot splits (CPU quality only)."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from edgead.benchmark import _dataset_fingerprint, _fixed_grid, _selected_samples, experiment_matrix
from edgead.data import (
    DEFAULT_CATEGORIES, DEFAULT_QUANTILE, DEFAULT_SEEDS, DEFAULT_SHOTS, DEMO_MARKER,
    fewshot_split, load_image, load_mask, test_samples,
)
from edgead.metrics import PixelAUROC, image_auroc
from edgead.models import Detector


def configurations(side):
    configs = list(experiment_matrix("portable", ["E3", "E4"], [side]))
    if side == 224:
        pca = next(config for config in configs if config.method == "subspace")
        configs.append(replace(pca, rank=64))
    return configs


def detector(config, seed):
    return Detector(
        config.method, config.backbone, config.resolution, seed=seed,
        rank=config.rank or 64, coreset=config.coreset or 0.1,
    )


def evaluate(model, features, sizes, masks, samples, split, scratch):
    model.fit_features([features[path] for path in split.fit])
    calibration = [
        model.predict_features(features[path], sizes[path]).score for path in split.calibration
    ]
    if not np.isfinite(calibration).all():
        raise ValueError("Nonfinite calibration scores")
    threshold = float(np.quantile(calibration, DEFAULT_QUANTILE, method="higher"))
    scores = []
    labels = np.array([sample.label for sample in samples])
    with PixelAUROC(scratch) as pixels:
        for index, sample in enumerate(samples):
            output = model.predict_features(features[sample.image], sizes[sample.image])
            if index == 0:
                direct = model.predict(load_image(sample.image))
                if direct.score != output.score or not np.array_equal(direct.heatmap, output.heatmap):
                    raise ValueError(f"Cached and direct prediction differ for {sample.image}")
            pixels.add(*_fixed_grid(output.heatmap, masks[sample.image], 128))
            scores.append(output.score)
        pixel_auc = pixels.compute()
    decisions = np.array(scores) > threshold
    return dict(
        images=len(samples), anomalies=int(labels.sum()), image_auroc=image_auroc(labels, scores),
        pixel_auroc_128=pixel_auc, threshold=threshold,
        tp=int(decisions[labels == 1].sum()), fp=int(decisions[labels == 0].sum()),
        effective_rank=model.effective_rank, bank_vectors=model.bank_size,
        reference_bytes=model.feature_bytes,
    )


def category_rows(data, category, side, scratch):
    seeds = DEFAULT_SEEDS if side == 224 else (11,)
    limit = None if side == 224 else 12
    samples = _selected_samples(test_samples(data, category), limit)
    splits = {(shot, seed): fewshot_split(data, category, shot, seed)
              for shot in DEFAULT_SHOTS for seed in seeds}
    paths = {sample.image for sample in samples}
    for split in splits.values():
        paths.update(split.fit)
        paths.update(split.calibration)
    configs = configurations(side)
    for method in ("subspace", "patchcore"):
        variants = [config for config in configs if config.method == method]
        extractor = detector(variants[0], seeds[0])
        features, sizes = {}, {}
        for path in sorted(paths):
            image = load_image(path)
            sizes[path] = image.size
            features[path] = extractor.extract(image)
        masks = {s.image: load_mask(s.mask, sizes[s.image]) if s.mask else None for s in samples}
        for (shot, seed), split in splits.items():
            fingerprint = _dataset_fingerprint(data, samples, split)
            for config in variants:
                yield dict(
                    category=category, shots=shot, seed=seed, method=method, backbone=config.backbone,
                    resolution=side, rank=config.rank, coreset=config.coreset, split_id=fingerprint,
                    **evaluate(detector(config, seed), features, sizes, masks, samples, split, scratch),
                )
            print(f"{side}px {category} {method} {shot}-shot seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--resolution", required=True, type=int, choices=(112, 224),
                        help="112 repeats the limited cloud split; 224 uses the full four-class test set.")
    parser.add_argument("--out", required=True, type=Path, help="New output CSV")
    args = parser.parse_args()
    if (args.data / DEMO_MARKER).exists():
        parser.error("This evaluation requires real MVTec AD data")
    if args.out.exists():
        parser.error(f"Output already exists at {args.out}")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as scratch:
        temp = Path(scratch) / "runs.csv"
        with temp.open("w", newline="") as file:
            writer = None
            for category in DEFAULT_CATEGORIES:
                for row in category_rows(args.data, category, args.resolution, Path(scratch)):
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
        temp.replace(args.out)


if __name__ == "__main__":
    main()

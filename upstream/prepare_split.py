"""Materialize the benchmark's MVTec shot splits for the official paper runners."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from edgead.data import (
    DEFAULT_CALIBRATION_COUNT,
    DEFAULT_CATEGORIES,
    DEFAULT_SEEDS,
    DEFAULT_SHOTS,
    DEMO_MARKER,
    fewshot_split,
    test_samples,
)


def link_png(source: Path, destination: Path) -> None:
    if source.suffix != ".png":
        raise ValueError(f"The official SubspaceAD MVTec loader expects .png files: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source)


def prepare_split(args: argparse.Namespace) -> Path:
    source = args.data.resolve(strict=True)
    output = args.out.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists: {output}")
    if output.resolve().is_relative_to(source):
        raise ValueError("Use an output directory outside the source dataset.")

    for values in (args.shots, args.seeds, args.categories):
        if len(values) != len(set(values)):
            raise ValueError("Shots, seeds and categories must each contain unique values.")

    samples_by_category = {
        category: test_samples(source, category) for category in args.categories
    }
    dataset_kind = "synthetic" if (source / DEMO_MARKER).is_file() else "mvtec-ad"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".upstream-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        for shots in args.shots:
            for seed in args.seeds:
                setting = staging / f"shot-{shots}" / f"seed-{seed}"
                manifest = []
                for category, samples in samples_by_category.items():
                    split = fewshot_split(source, category, shots, seed, args.calibration_count)
                    category_dir = setting / category
                    for path in split.fit:
                        link_png(path, category_dir / "train" / "good" / path.name)
                    for sample in samples:
                        image_path = category_dir / "test" / sample.defect / sample.image.name
                        link_png(sample.image, image_path)
                        if sample.mask is not None:
                            mask_path = category_dir / "ground_truth" / sample.defect / sample.mask.name
                            link_png(sample.mask, mask_path)
                    manifest.append(
                        {
                            "category": category,
                            "seed": seed,
                            "shots": shots,
                            "fit_files": [path.relative_to(source).as_posix() for path in split.fit],
                            "calibration_files": [
                                path.relative_to(source).as_posix() for path in split.calibration
                            ],
                            "test_images": [
                                sample.image.relative_to(source).as_posix() for sample in samples
                            ],
                            "test_masks": [
                                sample.mask.relative_to(source).as_posix() if sample.mask else None
                                for sample in samples
                            ],
                        }
                    )
                (setting / "split.json").write_text(
                    json.dumps(
                        {"dataset_kind": dataset_kind, "source": str(source), "splits": manifest},
                        indent=2,
                    ) + "\n",
                    encoding="utf-8",
                )
        staging.rename(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Source MVTec AD directory")
    parser.add_argument("--out", required=True, type=Path, help="New directory for symlink views")
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--shots", nargs="+", type=int, default=DEFAULT_SHOTS)
    parser.add_argument("--calibration-count", type=int, default=DEFAULT_CALIBRATION_COUNT)
    try:
        output = prepare_split(parser.parse_args())
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(output)


if __name__ == "__main__":
    main()

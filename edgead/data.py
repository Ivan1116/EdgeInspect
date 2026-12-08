"""MVTec AD layout, shared normal splits, and repeatable demo data."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2s
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw


DEFAULT_CATEGORIES = ("bottle", "screw", "metal_nut", "capsule")
DEFAULT_SEEDS = (11, 22, 33)
DEFAULT_SHOTS = (1, 2, 4)
DEFAULT_CALIBRATION_COUNT = 8
DEFAULT_QUANTILE = 0.95
DEMO_MARKER = ".edgead-synthetic"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class FewShotSplit:
    fit: tuple[Path, ...]
    calibration: tuple[Path, ...]


@dataclass(frozen=True)
class TestSample:
    image: Path
    mask: Path | None
    defect: str
    label: int


def load_image(path: Path | str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def load_mask(path: Path | str, size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as mask:
        if size is not None and mask.size != size:
            raise ValueError(f"Mask {path} has size {mask.size}, expected {size}.")
        return np.asarray(mask.convert("L")) > 0


def _images(folder: Path) -> tuple[Path, ...]:
    if not folder.is_dir():
        raise ValueError(f"Image directory is missing: {folder}")
    return tuple(
        path
        for path in sorted(folder.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _validate_category(category: str) -> None:
    if not category or Path(category).name != category or category in {".", ".."}:
        raise ValueError(f"Invalid category: {category!r}")


def _category(root: Path | str, category: str) -> Path:
    _validate_category(category)
    root = Path(root)
    path = root if root.name == category and (root / "train").is_dir() else root / category
    if not path.is_dir():
        raise ValueError(f"MVTec category is missing: {path}")
    return path


def fewshot_split(
    root: Path | str,
    category: str,
    shots: int,
    seed: int,
    calibration_count: int = DEFAULT_CALIBRATION_COUNT,
) -> FewShotSplit:
    """Draw held-out calibration normals first, so 1/2/4-shot fits are nested."""
    if shots < 1 or calibration_count < 1:
        raise ValueError("shots and calibration_count must be positive.")
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    normals = _images(_category(root, category) / "train" / "good")
    if len(normals) < shots + calibration_count:
        raise ValueError(
            f"{category} has {len(normals)} normal training images. "
            f"{shots} fit and {calibration_count} calibration images are required."
        )
    order = np.random.default_rng(seed).permutation(len(normals))
    calibration = tuple(normals[index] for index in order[:calibration_count])
    fit = tuple(normals[index] for index in order[calibration_count:calibration_count + shots])
    return FewShotSplit(fit=fit, calibration=calibration)


def test_samples(root: Path | str, category: str) -> tuple[TestSample, ...]:
    path = _category(root, category)
    test = path / "test"
    if not test.is_dir():
        raise ValueError(f"Test directory is missing: {test}")
    samples = []
    for folder in sorted(test.iterdir()):
        if folder.name.startswith(".") or not folder.is_dir():
            continue
        for image in _images(folder):
            if folder.name == "good":
                samples.append(TestSample(image, None, folder.name, 0))
                continue
            mask = path / "ground_truth" / folder.name / f"{image.stem}_mask.png"
            if not mask.is_file():
                raise ValueError(f"Ground-truth mask is missing: {mask}")
            samples.append(TestSample(image, mask, folder.name, 1))
    if {sample.label for sample in samples} != {0, 1}:
        raise ValueError(f"{category} needs both normal and anomalous test images.")
    return tuple(samples)


def fit_and_calibrate(detector, split: FewShotSplit, quantile: float = DEFAULT_QUANTILE) -> float:
    if not 0 < quantile <= 1:
        raise ValueError("quantile must lie in (0, 1].")
    detector.fit([load_image(path) for path in split.fit])
    scores = [detector.predict(load_image(path)).score for path in split.calibration]
    if not scores or not np.all(np.isfinite(scores)):
        raise ValueError("Calibration requires finite scores from held-out normal images.")
    return float(np.quantile(scores, quantile, method="higher"))


def make_demo_dataset(
    root: Path | str, classes: Iterable[str] = DEFAULT_CATEGORIES
) -> Path:
    """Generate labeled synthetic images without overwriting or mixing a real dataset."""
    classes = tuple(classes)
    for category in classes:
        _validate_category(category)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / DEMO_MARKER
    if not marker.exists():
        if any(root.iterdir()):
            raise ValueError(f"Synthetic images require an empty dataset directory: {root}")
        marker.write_text("edgead synthetic dataset v1\n", encoding="utf-8")

    for category in classes:
        path = root / category
        if path.exists():
            continue
        seed = int.from_bytes(blake2s(category.encode(), digest_size=4).digest(), "little")
        rng = np.random.default_rng(seed)
        with TemporaryDirectory(prefix=".generate-", dir=root) as temporary:
            staging = Path(temporary) / "category"
            specs = (
                ("train", "good", 18),
                ("test", "good", 6),
                ("test", "scratch", 4),
                ("test", "discoloration", 4),
            )
            for split, defect, count in specs:
                folder = staging / split / defect
                folder.mkdir(parents=True)
                mask_folder = staging / "ground_truth" / defect
                if defect != "good":
                    mask_folder.mkdir(parents=True)
                for index in range(count):
                    image, mask = _demo_image(category, defect, rng)
                    image.save(folder / f"{index:03}.png")
                    if mask is not None:
                        mask.save(mask_folder / f"{index:03}_mask.png")
            try:
                staging.rename(path)
            except OSError:
                if not path.is_dir():
                    raise
    return root


def _demo_image(category: str, defect: str, rng: np.random.Generator):
    width, height = 320, 240
    dx, dy = (int(value) for value in rng.integers(-7, 8, 2))
    silhouette = Image.new("L", (width, height))
    draw = ImageDraw.Draw(silhouette)
    if category == "screw":
        draw.polygon(
            [(90 + dx, 86 + dy), (118 + dx, 86 + dy), (135 + dx, 106 + dy),
             (230 + dx, 106 + dy), (249 + dx, 120 + dy), (230 + dx, 134 + dy),
             (135 + dx, 134 + dy), (118 + dx, 154 + dy), (90 + dx, 154 + dy)],
            fill=255,
        )
        tint = (149, 163, 170)
    elif category == "metal_nut":
        vertices = [
            (160 + dx + 83 * math.cos(angle), 120 + dy + 76 * math.sin(angle))
            for angle in np.arange(6) * math.pi / 3
        ]
        draw.polygon(vertices, fill=255)
        draw.ellipse((130 + dx, 94 + dy, 190 + dx, 146 + dy), fill=0)
        tint = (151, 164, 169)
    elif category == "bottle":
        draw.rounded_rectangle((104 + dx, 69 + dy, 216 + dx, 204 + dy), radius=24, fill=255)
        draw.rectangle((142 + dx, 35 + dy, 178 + dx, 80 + dy), fill=255)
        draw.rounded_rectangle((137 + dx, 32 + dy, 182 + dx, 49 + dy), radius=4, fill=255)
        tint = (120, 165, 161)
    else:
        draw.rounded_rectangle((59 + dx, 81 + dy, 261 + dx, 159 + dy), radius=38, fill=255)
        tint = (175, 165, 141)

    yy, xx = np.indices((height, width), dtype=np.float32)
    foreground = np.asarray(silhouette) > 0
    noise = rng.normal(0, 2.1, (height, width))
    lighting = 17 * np.exp(-((xx - 140 - dx) ** 2 + (yy - 89 - dy) ** 2) / 9400)
    base = 31 + 11 * yy / height + lighting * 0.4 + noise
    variation = 4 * np.sin((xx + yy * 0.38) / 6.0) + 2 * np.cos(yy / 3.0)
    if category == "screw":
        threads = (xx > 135 + dx) * (8 * np.cos((xx - yy * 0.45) / 2.6))
        variation += threads
    if category == "capsule":
        variation -= 32 * (xx > 157 + dx)
    object_light = lighting + variation + noise - 19 * ((yy - 116 - dy) / 86) ** 2
    rgb = np.where(
        foreground[:, :, None],
        object_light[:, :, None] + np.array(tint),
        base[:, :, None] + np.array([1, 6, 9]),
    )

    mask_image = None
    if defect != "good":
        mask = Image.new("L", (width, height))
        scratch = ImageDraw.Draw(mask)
        start_x = (114 if category == "metal_nut" else 160) + dx + int(rng.integers(-6, 7))
        start_y = 116 + dy + int(rng.integers(-9, 10))
        if defect == "scratch":
            scratch.line(
                [(start_x - 17, start_y + 9), (start_x, start_y), (start_x + 16, start_y - 8)],
                fill=255,
                width=int(rng.integers(2, 5)),
            )
            delta = np.array([74, 70, 63])
        else:
            radius = int(rng.integers(4, 12))
            scratch.ellipse(
                (start_x - radius, start_y - radius, start_x + radius, start_y + radius),
                fill=255,
            )
            delta = np.array([44, -32, -38])
        affected = (np.asarray(mask) > 0) & foreground
        rgb[affected] += delta
        mask_image = Image.fromarray(affected.astype(np.uint8) * 255)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)), mask_image

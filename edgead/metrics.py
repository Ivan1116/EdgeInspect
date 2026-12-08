"""Exact binary AUROC for image scores and native-resolution heatmaps."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO

import numpy as np


_SORT_CHUNK = 4_000_000
_COMPARE_CHUNK = 1_000_000
_SCORE_DTYPE = np.float64


def _twice_ranks(reference: np.ndarray, queries: np.ndarray) -> int:
    """Count two for every query win and one for every tied score."""
    if reference.size < queries.size:
        queries.sort()
        return 2 * reference.size * queries.size - _twice_ranks(queries, reference)

    strict = np.searchsorted(reference, queries, side="left")
    inclusive = np.searchsorted(reference, queries, side="right")
    return int(strict.sum(dtype=np.int64)) + int(inclusive.sum(dtype=np.int64))


def image_auroc(
    labels: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray
) -> float | None:
    """Return the probability an anomaly ranks higher than a good image."""
    label_array = np.asarray(labels)
    score_array = np.asarray(scores, dtype=_SCORE_DTYPE)
    if label_array.ndim != 1 or score_array.shape != label_array.shape:
        raise ValueError("Image labels and scores must have matching one-dimensional shapes.")
    if not np.all((label_array == 0) | (label_array == 1)):
        raise ValueError("Image labels must be binary.")
    if not np.isfinite(score_array).all():
        raise ValueError("Image scores must be finite.")

    positives = score_array[label_array == 1]
    negatives = np.sort(score_array[label_array == 0])
    if not positives.size or not negatives.size:
        return None
    return _twice_ranks(negatives, positives) / (2 * positives.size * negatives.size)


class PixelAUROC:
    """Accumulate native pixel scores on disk and compare them in bounded chunks."""

    def __init__(self, scratch: Path | None = None) -> None:
        self.scratch = scratch
        self._files: tuple[BinaryIO, BinaryIO] | None = None
        self._stack = ExitStack()
        self._counts = [0, 0]

    def __enter__(self) -> PixelAUROC:
        if self._files is not None:
            raise RuntimeError("PixelAUROC is already open.")
        with ExitStack() as opening:
            good = opening.enter_context(TemporaryFile(mode="w+b", buffering=0, dir=self.scratch))
            defect = opening.enter_context(TemporaryFile(mode="w+b", buffering=0, dir=self.scratch))
            self._stack = opening.pop_all()
        self._files = (good, defect)
        self._counts = [0, 0]
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._stack.close()
        self._files = None

    def add(self, heatmap: np.ndarray, mask: np.ndarray | None) -> None:
        """Record a heatmap and matching defect mask. Good images use mask=None."""
        if self._files is None:
            raise RuntimeError("Use PixelAUROC as a context manager.")
        scores = np.asarray(heatmap)
        if scores.ndim != 2 or not scores.size:
            raise ValueError("A heatmap must be a nonempty two-dimensional array.")
        if mask is not None:
            mask = np.asarray(mask)
            if mask.shape != scores.shape:
                raise ValueError("A defect mask must match the heatmap shape.")
            mask = mask.ravel()

        scores = scores.ravel()
        for start in range(0, scores.size, _COMPARE_CHUNK):
            end = start + _COMPARE_CHUNK
            batch = np.asarray(scores[start:end], dtype=_SCORE_DTYPE)
            if not np.isfinite(batch).all():
                raise ValueError("Pixel scores must be finite.")
            if mask is None:
                self._write(0, batch)
                continue
            defect = mask[start:end] != 0
            self._write(0, batch[~defect])
            self._write(1, batch[defect])

    def _write(self, label: int, scores: np.ndarray) -> None:
        assert self._files is not None
        scores.tofile(self._files[label])
        self._counts[label] += scores.size

    def compute(self) -> float | None:
        """Calculate exact AUROC with half credit for ties and no pixel sampling."""
        if self._files is None:
            raise RuntimeError("Use PixelAUROC as a context manager.")
        negatives, positives = self._counts
        if not negatives or not positives:
            return None

        minority_label = int(positives < negatives)
        minority = self._files[minority_label]
        majority = self._files[1 - minority_label]
        minority.seek(0)
        rank_total = 0
        while (reference := np.fromfile(minority, dtype=_SCORE_DTYPE, count=_SORT_CHUNK)).size:
            reference.sort()
            majority.seek(0)
            while (queries := np.fromfile(majority, dtype=_SCORE_DTYPE, count=_COMPARE_CHUNK)).size:
                rank_total += _twice_ranks(reference, queries)

        denominator = 2 * positives * negatives
        if minority_label == 1:
            rank_total = denominator - rank_total
        return rank_total / denominator

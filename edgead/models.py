"""Fit normal-only reference features and predict patch anomaly scores."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.linalg import eigh
from scipy.ndimage import correlate1d, gaussian_filter

from .backbones import PatchFeatures, TorchBackbone, canonical_backbone, load_backbone


@dataclass(frozen=True, slots=True)
class Prediction:
    score: float
    heatmap: np.ndarray
    backbone_ms: float
    scoring_ms: float
    postprocess_ms: float


def _fit_pca(values: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    centered = values.astype(np.float64)
    mean = centered.mean(axis=0)
    centered -= mean
    samples, dimension = centered.shape

    # A sample Gram matrix avoids a large decomposition for a few patches with
    # a high-dimensional embedding. The right singular vectors span the same PCA.
    sample_space = samples < dimension
    gram = centered @ centered.T if sample_space else centered.T @ centered
    eigenvalues, vectors = eigh(gram, check_finite=False)
    eigenvalues = eigenvalues[::-1]
    tolerance = max(samples, dimension) * np.finfo(eigenvalues.dtype).eps * eigenvalues[0]
    available = min(samples - 1, int(np.count_nonzero(eigenvalues > tolerance)))
    if rank == 0 and available:
        accumulated = np.cumsum(eigenvalues[:available])
        rank = int(np.searchsorted(accumulated, 0.99 * accumulated[-1]) + 1)
    rank = min(rank, available)

    basis = vectors[:, vectors.shape[1] - rank:][:, ::-1]
    if sample_space:
        basis = (centered.T @ basis) / np.sqrt(eigenvalues[:rank])
    return mean.astype(np.float32), np.ascontiguousarray(basis, dtype=np.float32)


def _coreset(values: np.ndarray, ratio: float, seed: int) -> np.ndarray:
    size = max(1, int(len(values) * ratio))
    if size == len(values):
        return values

    rng = np.random.default_rng(seed)
    projected = values
    if values.shape[1] > 128:
        bound = 1 / np.sqrt(values.shape[1])
        projection = rng.uniform(-bound, bound, (values.shape[1], 128)).astype(np.float32)
        projected = values @ projection

    # PatchCore's approximate greedy sampler starts with mean distance to
    # random anchor features, and then maintains a single distance per patch.
    start = rng.choice(len(projected), size=min(10, len(projected)), replace=False)
    squared_norms = np.einsum("ij,ij->i", projected, projected)

    def distances(index: int) -> np.ndarray:
        distance = squared_norms + squared_norms[index] - 2 * np.einsum("ij,j->i", projected, projected[index])
        return np.sqrt(np.maximum(distance, 0.0, out=distance), out=distance)

    nearest = np.mean([distances(index) for index in start], axis=0)
    selected = np.empty(size, dtype=np.intp)
    for index in range(size):
        anchor = int(nearest.argmax())
        selected[index] = anchor
        np.minimum(nearest, distances(anchor), out=nearest)
        nearest[anchor] = -np.inf
    return values[selected]


class Detector:
    """A frozen patch backbone and class-specific normal PCA or memory bank.

    ``rank=0`` retains 99% of the training feature variance. ``coreset`` is
    the retained fraction of training patches, independent of calibration.
    """

    def __init__(
        self,
        method: str,
        backbone: str,
        resolution: int,
        rank: int = 64,
        coreset: float = 0.1,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.method = method.lower().replace("-", "")
        if self.method == "subspace":
            self.method = "subspacead"
        self.backbone = canonical_backbone(backbone)
        self.device = device
        if self.method not in {"subspacead", "patchcore"}:
            raise ValueError("method must be subspacead or patchcore")
        if not isinstance(resolution, int) or resolution < 28:
            raise ValueError("resolution must be an integer of at least 28 pixels")
        if not isinstance(rank, int) or rank < 0:
            raise ValueError("PCA rank must be a nonnegative integer")
        if not 0 < coreset <= 1:
            raise ValueError("coreset must be a fraction in (0, 1]")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")

        self.resolution = resolution
        self.rank = rank
        self.coreset = coreset
        self.seed = seed
        self._backbone = load_backbone(self.method, self.backbone, device)
        self._gpu = isinstance(self._backbone, TorchBackbone) and self._backbone.device.type == "cuda"
        self._reference = None
        self._basis = None
        self._norms = None

    @property
    def model_bytes(self) -> int:
        """Bytes of parameters and persistent buffers in the deployed backbone."""
        return self._backbone.nbytes

    @property
    def feature_bytes(self) -> int:
        """Bytes of the fitted mean and basis or retained patch embeddings."""
        if self._reference is None:
            return 0
        return int(self._reference.nbytes + (self._basis.nbytes if self._basis is not None else 0))

    @property
    def effective_rank(self) -> int | None:
        return None if self._basis is None else int(self._basis.shape[1])

    @property
    def bank_size(self) -> int | None:
        return None if self._norms is None else len(self._reference)

    @staticmethod
    def _as_numpy(values) -> np.ndarray:
        return values if isinstance(values, np.ndarray) else values.cpu().numpy()

    def _to_device(self, values: np.ndarray):
        if self._gpu:
            return self._backbone.torch.from_numpy(values).to(self._backbone.device)
        return values

    def extract(self, image: Image.Image) -> PatchFeatures:
        """Extract CPU embeddings for fitting or experiments sharing a frozen backbone."""
        feature = self._backbone.extract(image, self.resolution)
        return PatchFeatures(self._as_numpy(feature.values), feature.grid_shape)

    def fit(self, images: Sequence[Image.Image]) -> Detector:
        return self.fit_features([self.extract(image) for image in images])

    def fit_features(self, features: Sequence[PatchFeatures]) -> Detector:
        if not features:
            raise ValueError("At least one normal training image is required")
        values = np.concatenate([self._as_numpy(feature.values) for feature in features], dtype=np.float32)
        if self.method == "subspacead":
            mean, basis = _fit_pca(values, self.rank)
            self._reference = self._to_device(mean)
            self._basis = self._to_device(basis)
        else:
            bank = _coreset(values, self.coreset, self.seed)
            self._reference = self._to_device(bank)
            self._norms = self._to_device(np.einsum("ij,ij->i", bank, bank))
        return self

    def _residuals(self, values) -> np.ndarray:
        centered = values - self._reference
        reconstructed = (centered @ self._basis) @ self._basis.T
        difference = centered - reconstructed
        if self._gpu:
            return self._as_numpy(difference.square().sum(dim=1))
        return np.einsum("ij,ij->i", difference, difference)

    def _nearest_distances(self, values) -> np.ndarray:
        # Bound workspace independently of the query grid and coreset sizes.
        block = 256
        distances = []
        for start in range(0, len(values), block):
            query = values[start:start + block]
            if self._gpu:
                torch = self._backbone.torch
                nearest = torch.full((len(query),), torch.inf, device=query.device)
                query_norms = query.square().sum(dim=1)
            else:
                nearest = np.full(len(query), np.inf, dtype=np.float32)
                query_norms = np.einsum("ij,ij->i", query, query)

            for index in range(0, len(self._reference), 4096):
                bank = self._reference[index:index + 4096]
                norms = self._norms[index:index + 4096]
                pairwise = query_norms[:, None] + norms[None, :] - 2 * (query @ bank.T)
                if self._gpu:
                    nearest = torch.minimum(nearest, pairwise.amin(dim=1))
                else:
                    np.minimum(nearest, pairwise.min(axis=1), out=nearest)
            distances.append(nearest)
        if self._gpu:
            return self._as_numpy(torch.cat(distances).clamp_min_(0))
        return np.maximum(np.concatenate(distances), 0)

    def _postprocess(self, patch_map: np.ndarray, image_size: tuple[int, int]) -> tuple[float, np.ndarray]:
        model_size = (self.resolution, self.resolution)
        resized = np.array(Image.fromarray(patch_map).resize(model_size, Image.Resampling.BILINEAR))
        if self.method == "subspacead":
            # The upstream residual-map filter uses a 3-tap Gaussian at sigma 4.
            radius = np.exp(-0.5 / 4**2)
            weights = np.array([radius, 1.0, radius]) / (1.0 + 2.0 * radius)
            smooth = correlate1d(correlate1d(resized, weights, axis=0, mode="mirror"), weights, axis=1, mode="mirror")
            flattened = smooth.ravel()
            count = max(1, int(flattened.size * 0.01))
            score = float(np.partition(flattened, -count)[-count:].mean())
        else:
            score = float(patch_map.max())
            smooth = gaussian_filter(resized, sigma=4)
        heatmap = np.asarray(Image.fromarray(smooth).resize(image_size, Image.Resampling.BILINEAR))
        return score, heatmap

    def _predict_features(self, feature: PatchFeatures, image_size: tuple[int, int], backbone_ms: float) -> Prediction:
        if self._reference is None:
            raise RuntimeError("Fit the detector on normal images before predicting")
        started = perf_counter()
        values = feature.values
        if self._gpu and isinstance(values, np.ndarray):
            values = self._to_device(values)
        elif not self._gpu:
            values = self._as_numpy(values)
        if self.method == "subspacead":
            scores = self._residuals(values)
        else:
            scores = self._nearest_distances(values)
        self._backbone.synchronize()
        scoring_ms = (perf_counter() - started) * 1000

        started = perf_counter()
        score, heatmap = self._postprocess(scores.reshape(feature.grid_shape), image_size)
        return Prediction(score, heatmap, backbone_ms, scoring_ms, (perf_counter() - started) * 1000)

    def predict_features(self, feature: PatchFeatures, image_size: tuple[int, int]) -> Prediction:
        """Score cached embeddings. The backbone timing is zero for this path."""
        return self._predict_features(feature, image_size, backbone_ms=0.0)

    def predict(self, image: Image.Image) -> Prediction:
        self._backbone.synchronize()
        started = perf_counter()
        feature = self._backbone.extract(image, self.resolution)
        self._backbone.synchronize()
        backbone_ms = (perf_counter() - started) * 1000
        return self._predict_features(feature, image.size, backbone_ms)

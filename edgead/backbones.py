"""Frozen patch embeddings for SubspaceAD and PatchCore."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

import numpy as np
from PIL import Image


SMALL_PREFIX_DEPTH = 6

DINO_REVISIONS = {
    "small": "0d9846e56b43a21fa46d7f3f5070f0506a5795a9",
    "base": "a1d738ccfa7ae170945f210395d99dde8adb1805",
    "large": "e4c89a4e05589de9b3e188688a303d0f3c04d0f3",
    "giant": "8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb",
}


@dataclass(frozen=True, slots=True)
class PatchFeatures:
    values: Any
    grid_shape: tuple[int, int]


def canonical_backbone(name: str) -> str:
    name = name.lower().replace("-", "_")
    aliases = {
        "dinov2_vits14": "dinov2_small",
        "dinov2_vitb14": "dinov2_base",
        "dinov2_vitl14": "dinov2_large",
        "dinov2_vitg14": "dinov2_giant",
        "wideresnet50": "wide_resnet50_2",
    }
    return aliases.get(name, name)


class DemoBackbone:
    """Raw RGB tiles for generated demo specimens without pretrained weights."""

    nbytes = 0

    def synchronize(self) -> None:
        pass

    def extract(self, image: Image.Image, resolution: int) -> PatchFeatures:
        tile = 8
        grid = resolution // tile
        side = grid * tile
        image = image.convert("RGB").resize((side, side), Image.Resampling.BILINEAR)
        rgb = np.asarray(image, dtype=np.float32) / 255.0
        patches = rgb.reshape(grid, tile, grid, tile, 3).transpose(0, 2, 1, 3, 4)
        return PatchFeatures(patches.reshape(grid * grid, -1), (grid, grid))


class TorchBackbone:
    def __init__(self, name: str, device: str):
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("Install PyTorch to use pretrained backbones.") from error

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu, cuda, or a CUDA device such as cuda:0")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable in the current PyTorch runtime")
        self.is_dino = name.startswith("dinov2_")
        self.small_prefix = name == "dinov2_small_6block"
        if self.is_dino:
            self.model = self._load_dino(name.removeprefix("dinov2_"))
            self.resampling = Image.Resampling.BICUBIC
        else:
            self.model = self._load_cnn(name)
            self.embedding_dim = 1024 if name == "wide_resnet50_2" else 256
            self.resampling = Image.Resampling.BILINEAR

        self.model.requires_grad_(False).eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(3, 1, 1)
        self.nbytes = sum(
            tensor.numel() * tensor.element_size() for tensor in self.model.state_dict().values()
        )

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def _load_cnn(self, name: str):
        try:
            from torchvision.models import (
                ResNet18_Weights,
                Wide_ResNet50_2_Weights,
                resnet18,
                wide_resnet50_2,
            )
        except ImportError as error:
            raise RuntimeError("Install torchvision matching the installed PyTorch to use PatchCore.") from error

        if name == "wide_resnet50_2":
            network = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        else:
            network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # PatchCore stops its backbone pass after extracting layers 2 and 3.
        stem = self.torch.nn.Sequential(
            network.conv1, network.bn1, network.relu, network.maxpool, network.layer1
        )
        return self.torch.nn.ModuleList([stem, network.layer2, network.layer3])

    def _load_dino(self, size: str):
        try:
            from transformers import AutoModel
        except ImportError as error:
            raise RuntimeError("Install transformers to use DINOv2.") from error

        name = f"dinov2-with-registers-{size.replace('_', '-')}"
        local_root = os.environ.get("EDGEAD_DINO_MODEL_DIR")
        if local_root:
            local_path = Path(local_root).expanduser().resolve() / name
            if local_path.is_dir():
                model = AutoModel.from_pretrained(local_path, local_files_only=True, use_safetensors=True)
                if self.small_prefix and model.config.num_hidden_layers != SMALL_PREFIX_DEPTH:
                    raise ValueError(f"Expected {SMALL_PREFIX_DEPTH} DINOv2 Small blocks at {local_path}")
                return model
        if self.small_prefix:
            raise FileNotFoundError(
                f"Export {name} with python -m edgead.export_prefix and set EDGEAD_DINO_MODEL_DIR"
            )
        return AutoModel.from_pretrained(
            f"facebook/{name}", revision=DINO_REVISIONS[size], use_safetensors=True
        )

    def _dino_features(self, tensor) -> PatchFeatures:
        outputs = self.model(tensor, output_hidden_states=True)
        config = self.model.config
        depth = config.num_hidden_layers
        side = tensor.shape[-1] // config.patch_size
        front = 1 + config.num_register_tokens
        if self.small_prefix:
            # Preserve the Small 12-block model's original hidden-state indices.
            layers = range(3, SMALL_PREFIX_DEPTH + 1)
        elif depth >= 24:
            # Official SubspaceAD defaults for Large and its published Giant experiment.
            layers = range(-18, -11)
        else:
            # Preserve the default Large layer depth range on the smaller networks.
            layers = range(max(1, depth * 7 // 24), depth * 13 // 24 + 1)
        hidden = [outputs.hidden_states[layer][0, front:] for layer in layers]
        values = self.torch.stack(hidden).mean(dim=0)
        return PatchFeatures(values, (side, side))

    def _cnn_features(self, tensor) -> PatchFeatures:
        ops = self.torch.nn.functional
        stem, layer2, layer3 = self.model
        spatial2 = layer2(stem(tensor))
        spatial3 = layer3(spatial2)
        grid = tuple(spatial2.shape[-2:])
        embeddings = []
        for spatial in (spatial2, spatial3):
            height, width = spatial.shape[-2:]
            patches = ops.unfold(spatial, kernel_size=3, padding=1).transpose(1, 2)
            patches = ops.adaptive_avg_pool1d(patches.reshape(height * width, 1, -1), self.embedding_dim)
            # Adaptive averaging and spatial interpolation are linear. Pooling
            # first avoids aligning all nine coordinates of every CNN channel.
            if (height, width) != grid:
                patches = patches.reshape(height, width, -1).permute(2, 0, 1).unsqueeze(0)
                patches = ops.interpolate(patches, size=grid, mode="bilinear", align_corners=False)
                patches = patches.permute(0, 2, 3, 1).reshape(-1, 1, self.embedding_dim)
            embeddings.append(patches)
        stacked = self.torch.cat(embeddings, dim=-1)
        values = ops.adaptive_avg_pool1d(stacked, self.embedding_dim).squeeze(1)
        return PatchFeatures(values, grid)

    def extract(self, image: Image.Image, resolution: int) -> PatchFeatures:
        image = image.convert("RGB").resize((resolution, resolution), self.resampling)
        rgb = np.array(image, dtype=np.float32, copy=True) / 255.0
        with self.torch.inference_mode():
            tensor = self.torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)
            batch = ((tensor - self.mean) / self.std).unsqueeze(0)
            if self.is_dino:
                return self._dino_features(batch)
            return self._cnn_features(batch)


_BACKBONES: WeakValueDictionary[tuple[str, str, str | None, str | None], TorchBackbone] = WeakValueDictionary()


def load_backbone(method: str, name: str, device: str) -> DemoBackbone | TorchBackbone:
    if name == "demo":
        if device != "cpu":
            raise ValueError("The demo backbone requires --device cpu")
        return DemoBackbone()

    supported = {
        "subspacead": {f"dinov2_{size}" for size in DINO_REVISIONS} | {"dinov2_small_6block"},
        "patchcore": {"wide_resnet50_2", "resnet18"},
    }
    if name not in supported[method]:
        raise ValueError(f"Unsupported backbone {name!r} for {method}")

    # Independent fitted detectors for different classes or shots can share
    # immutable weights. Evicting the last detector releases the backbone.
    cache_key = (name, device, os.getenv("EDGEAD_DINO_MODEL_DIR"), os.getenv("TORCH_HOME"))
    backbone = _BACKBONES.get(cache_key)
    if backbone is None:
        backbone = TorchBackbone(name, device)
        _BACKBONES[cache_key] = backbone
    return backbone

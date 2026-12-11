"""The compressed Small backbone must use the same hidden-state indices as the original."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import torch
from PIL import Image
from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

from edgead.export_prefix import export_prefix
from edgead.models import Detector


class SmallPrefixTest(TestCase):
    def test_export_and_detector_readout(self):
        with TemporaryDirectory() as tmp, mock.patch.dict(os.environ, EDGEAD_DINO_MODEL_DIR=tmp):
            root = Path(tmp)
            source = root / "dinov2-with-registers-small"
            prefix = root / "dinov2-with-registers-small-6block"
            config = Dinov2WithRegistersConfig(
                hidden_size=384,
                num_hidden_layers=12,
                num_attention_heads=6,
                image_size=28,
                patch_size=14,
                mlp_ratio=0.25,
            )
            torch.manual_seed(11)
            Dinov2WithRegistersModel(config).save_pretrained(source)
            export_prefix(source, prefix)
            image = Image.fromarray(
                np.random.default_rng(11).integers(256, size=(28, 28, 3), dtype=np.uint8)
            )
            full = Detector("subspace", "dinov2-small", 28)
            compact = Detector("subspace", "dinov2-small-6block", 28)
            self.assertLess(compact.model_bytes, full.model_bytes)
            np.testing.assert_array_equal(compact.extract(image).values, full.extract(image).values)
            with self.assertRaises(FileExistsError):
                export_prefix(source, prefix)

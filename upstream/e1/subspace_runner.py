"""Run official SubspaceAD with optional lossless storage for its intermediate values."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from functools import wraps
from pathlib import Path

import numpy as np
from layout import MODEL, ROOT, SOURCE

sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(SOURCE / "src"))
from src.subspacead.core.extractor import FeatureExtractor


def keep_saliency_attention(model, layer):
    """Narrow Transformers' output recorder. All attention blocks still use eager FP32."""
    from transformers.utils.generic import _CAN_RECORD_REGISTRY, OutputRecorder

    name = f"encoder.layer.{layer}.attention.attention"
    target = model.get_submodule(name)
    count = model.config.num_hidden_layers
    registry = _CAN_RECORD_REGISTRY[str(type(model))]
    if registry["attentions"] is not type(target):
        raise ValueError("Unexpected Transformers output recorder")
    registry["attentions"] = OutputRecorder(type(target), index=1, layer_name=name)

    def restore_index(module, inputs, output):
        (one,) = output.attentions
        output.attentions = (None,) * layer + (one,) + (None,) * (count - layer - 1)
        return output

    model.register_forward_hook(restore_index)


def install_extractor(resolution, use_cache=True):
    original_init = FeatureExtractor.__init__
    original_extract = FeatureExtractor.extract_tokens
    # Bind cached embeddings to the exact local checkpoint and processor files.
    fingerprint = hashlib.sha256()
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
        with (MODEL / filename).open("rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024**2), b""):
                fingerprint.update(chunk)
    cache = ROOT / ".feature-cache" / fingerprint.hexdigest() / str(resolution)
    cache.mkdir(parents=True, exist_ok=True)

    @wraps(original_init)
    def initialize(self, path):
        if Path(path).resolve() != MODEL.resolve():
            raise ValueError("Unknown model")
        original_init(self, path)
        if resolution == 672:
            keep_saliency_attention(self.model, 6)

    @wraps(original_extract)
    def extract(
        self,
        images,
        res,
        layers,
        agg_method,
        grouped_layers=(),
        docrop=False,
        use_clahe=False,
        dino_saliency_layer=0,
    ):
        if res != resolution or dino_saliency_layer != 6 or len(images) != 1:
            raise ValueError("Unexpected extractor configuration")
        args = (
            images,
            res,
            layers,
            agg_method,
            grouped_layers,
            docrop,
            use_clahe,
            dino_saliency_layer,
        )
        if not use_cache:
            return original_extract(self, *args)
        (im,) = images
        key = hashlib.sha256(
            json.dumps(
                [
                    res,
                    layers,
                    agg_method,
                    grouped_layers,
                    docrop,
                    use_clahe,
                    dino_saliency_layer,
                    im.mode,
                    im.size,
                ]
            ).encode()
        )
        key.update(im.tobytes())
        digest = key.hexdigest()
        dest = cache / digest[:2] / (digest + ".npz")
        if dest.exists():
            with np.load(dest, allow_pickle=False) as packed:
                return packed["tokens"], tuple(packed["grid"].tolist()), packed["mask"]
        tokens, grid, mask = original_extract(self, *args)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            tmp = f.name
            np.savez(f, tokens=tokens, grid=grid, mask=mask)
        os.replace(tmp, dest)
        return tokens, grid, mask

    FeatureExtractor.__init__ = initialize
    FeatureExtractor.extract_tokens = extract


class PixelBatches:
    """Preserve the original pixel order and dtype without making Python scalar objects."""

    def __init__(self):
        self.parts = []

    def extend(self, array):
        self.parts.append(array)

    def __array__(self, dtype=None):
        data = np.concatenate(self.parts)
        return data if dtype is None else data.astype(dtype, copy=False)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("resolution", type=int, choices=[336, 672])
    parser.add_argument("shot", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("category")
    parser.add_argument("output")
    opts = parser.parse_args()
    install_extractor(opts.resolution)
    file = SOURCE / "main.py"
    code = file.read_text()
    for array in ["px_true_all", "px_pred_all_auroc", "px_pred_all_normalized"]:
        init = f"{array} = []"
        if code.count(init) != 1:
            raise ValueError(init)
        code = code.replace(init, f"{array} = PixelBatches()")
    sys.argv = [
        str(file),
        "--dataset_name",
        "mvtec_ad",
        "--dataset_path",
        str(ROOT / "splits" / f"shot-{opts.shot}" / f"seed-{opts.seed}"),
        "--categories",
        opts.category,
        "--image_res",
        str(opts.resolution),
        "--k_shot",
        str(opts.shot),
        "--layers=-12,-13,-14,-15,-16,-17,-18",
        "--agg_method",
        "mean",
        "--model_ckpt",
        str(MODEL),
        "--aug_count",
        "30",
        "--pca_ev",
        "0.99",
        "--seed",
        str(opts.seed),
        "--outdir",
        str(opts.output),
    ]
    globals_ = {"__name__": "__main__", "__file__": str(file), "PixelBatches": PixelBatches}
    exec(compile(code, str(file), "exec"), globals_)


if __name__ == "__main__":
    run()

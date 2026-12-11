"""Compare native and memory-limited feature extraction, including a full 672-pixel reference."""

import gc
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from subspace_runner import MODEL, ROOT, FeatureExtractor, keep_saliency_attention
from transformers.utils.generic import _CAN_RECORD_REGISTRY

manifest = json.loads((ROOT / "splits/shot-1/seed-11/split.json").read_text())
p = Path(manifest["source"]) / "bottle/test/broken_large/000.png"
(ROOT / ".feature-cache").mkdir(parents=True, exist_ok=True)
img = Image.open(p).convert("RGB")
torch.manual_seed(11)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
extractor = FeatureExtractor(str(MODEL))
model = extractor.model
registry = _CAN_RECORD_REGISTRY[str(type(model))]
original_recorder = registry["attentions"]
key = [-12, -13, -14, -15, -16, -17, -18]


def features(res):
    return extractor.extract_tokens([img], res, key, "mean", [], False, False, 6)


report = {}
for res in (336, 672):
    if res == 336:
        expected = features(res)
    else:
        # Retain every attention output in the native recorder. Unused outputs
        # are spilled to a file and mapped back lazily, selected layer 6 stays on GPU.
        selected = model.encoder.layer[6].attention.attention
        with tempfile.TemporaryDirectory(dir=ROOT / ".feature-cache") as scratch:
            spilled = []

            def save_weights(values, weights):
                array = weights.detach().cpu().numpy()
                path = Path(scratch) / f"attn-{len(spilled)}.bin"
                with path.open("wb") as f:
                    array.tofile(f)
                    os.fsync(f.fileno())
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                mapped = np.memmap(path, dtype=array.dtype, shape=array.shape, mode="c")
                spilled.append(path)
                return values, torch.from_numpy(mapped)

            with ExitStack() as stack:
                for block in model.encoder.layer:
                    layer = block.attention.attention
                    if layer is selected:
                        continue
                    original = layer.forward

                    def spill(*args, _forward=original, **kwargs):
                        return save_weights(*_forward(*args, **kwargs))

                    stack.enter_context(patch.object(layer, "forward", spill))
                expected = features(res)
            if len(spilled) != 39:
                raise RuntimeError(len(spilled))
    hook_ids = set(model._forward_hooks)
    keep_saliency_attention(model, 6)
    actual = features(res)
    for hook_id in set(model._forward_hooks) - hook_ids:
        del model._forward_hooks[hook_id]
    registry["attentions"] = original_recorder
    row = {
        "grid": tuple(actual[1]),
        "tokens_equal": np.array_equal(actual[0], expected[0]),
        "saliency_equal": np.array_equal(actual[2], expected[2]),
        "max_token_delta": float(np.abs(actual[0] - expected[0]).max()),
        "max_saliency_delta": float(np.abs(actual[2] - expected[2]).max()),
    }
    assert expected[1] == actual[1] and row["tokens_equal"] and row["saliency_equal"], row
    report[str(res)] = row
    print(res, row, flush=True)
    (ROOT / "feature-validation.json").write_text(json.dumps(report, indent=2) + "\n")
    gc.collect()
    torch.cuda.empty_cache()

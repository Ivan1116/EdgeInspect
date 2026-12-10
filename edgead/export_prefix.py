"""Export the six DINOv2 Small blocks used by EdgeInspect's SubspaceAD readout."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .backbones import SMALL_PREFIX_DEPTH


def export_prefix(source: Path, destination: Path) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    config = json.loads((source / "config.json").read_text())
    if (config.get("model_type"), config.get("num_hidden_layers"), config.get("hidden_size")) != (
        "dinov2_with_registers",
        12,
        384,
    ):
        raise ValueError("Expected the 12-block DINOv2-with-registers Small checkpoint.")
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    depth = SMALL_PREFIX_DEPTH
    config.update(
        num_hidden_layers=depth,
        out_indices=[depth],
        out_features=[f"stage{depth}"],
        stage_names=["stem"] + [f"stage{i}" for i in range(1, depth + 1)],
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "model"
        staged.mkdir()
        with safe_open(source / "model.safetensors", framework="pt", device="cpu") as checkpoint:
            weights = {
                key: checkpoint.get_tensor(key)
                for key in checkpoint.keys()
                if not key.startswith("encoder.layer.") or int(key.split(".")[2]) < depth
            }
            save_file(weights, staged / "model.safetensors", metadata={"format": "pt"})
        (staged / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        staged.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Original Small checkpoint directory"
    )
    parser.add_argument("--out", type=Path, required=True, help="New compact checkpoint directory")
    args = parser.parse_args()
    export_prefix(args.source, args.out)

"""Compare feature compression and a six-block DINOv2-Small readout on a Pi 4B."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import random
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from edgead.benchmark import _fixed_grid
from edgead.data import (
    fewshot_split,
    fit_and_calibrate,
    load_image,
    load_mask,
    test_samples,
)
from edgead.metrics import PixelAUROC, image_auroc
from edgead.models import Detector

VARIANTS = ("full-r64", "tailcut-r64", "full-r16", "bank-10pct", "bank-2.5pct")


def make_detectors(seed, models):
    os.environ["EDGEAD_DINO_MODEL_DIR"] = str(models)
    detectors = {}
    for name, rank in [("full-r64", 64), ("full-r16", 16)]:
        detectors[name] = Detector("subspace", "dinov2-small", 224, rank=rank, seed=seed)
    for name, fraction in [("bank-10pct", 0.10), ("bank-2.5pct", 0.025)]:
        detectors[name] = Detector("patchcore", "resnet18", 224, coreset=fraction, seed=seed)
    detectors["tailcut-r64"] = Detector("subspace", "dinov2-small-6block", 224, rank=64, seed=seed)
    return detectors


def board_sample():
    def read(command):
        return subprocess.check_output(["vcgencmd", command], text=True).strip()

    return {"temp": read("measure_temp"), "throttled": read("get_throttled")}


def run(args, seed, output_dir):
    data = args.data.resolve()
    split = fewshot_split(data, "bottle", args.shots, seed)
    samples = list(test_samples(data, "bottle"))
    assert len(samples) == 83
    random.Random(seed).shuffle(samples)
    order = list(VARIANTS)
    random.Random(seed).shuffle(order)
    detectors = make_detectors(seed, args.models.resolve())
    calibration_image = load_image(split.calibration[0])
    thresholds = {}
    for name, model in detectors.items():
        thresholds[name] = fit_and_calibrate(model, split)
        for _ in range(3):
            model.predict(calibration_image)

    rows = {name: [] for name in VARIANTS}
    thermal = []
    summary = []
    with (
        ExitStack() as stack,
        (output_dir / f"seed-{seed}-images.csv").open("w", newline="") as file,
    ):
        pixels = {name: stack.enter_context(PixelAUROC(args.out)) for name in VARIANTS}
        columns = [
            "seed",
            "image",
            "label",
            "variant",
            "position",
            "infer_ms",
            "e2e_ms",
            "backbone_ms",
            "scoring_ms",
            "score",
            "decision",
            "heatmap_sha256",
        ]
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for index, sample in enumerate(samples):
            if index % 12 == 0:
                thermal.append(dict(index=index, **board_sample()))
                print(f"seed={seed} image={index + 1}/83", flush=True)
            mask = load_mask(sample.mask) if sample.mask else None
            rotated = order[index % len(order) :] + order[: index % len(order)]
            for position, name in enumerate(rotated):
                start = perf_counter()
                image = load_image(sample.image)
                decoded = perf_counter()
                output = detectors[name].predict(image)
                end = perf_counter()
                row = dict(
                    seed=seed,
                    image=sample.image.relative_to(data).as_posix(),
                    label=sample.label,
                    variant=name,
                    position=position,
                    infer_ms=1000 * (end - decoded),
                    e2e_ms=1000 * (end - start),
                    backbone_ms=output.backbone_ms,
                    scoring_ms=output.scoring_ms,
                    score=output.score,
                    decision=int(output.score > thresholds[name]),
                    heatmap_sha256=hashlib.sha256(output.heatmap.tobytes()).hexdigest(),
                )
                writer.writerow(row)
                rows[name].append(row)
                pixels[name].add(*_fixed_grid(output.heatmap, mask, 128))
        for name, model in detectors.items():
            series = rows[name]
            stats = {
                f"{key}_p{q}": float(np.percentile([r[key] for r in series], q))
                for key in ("infer_ms", "e2e_ms", "backbone_ms", "scoring_ms")
                for q in (50, 95)
            }
            summary.append(
                dict(
                    seed=seed,
                    variant=name,
                    n=len(series),
                    threshold=thresholds[name],
                    image_auroc=image_auroc(
                        [r["label"] for r in series], [r["score"] for r in series]
                    ),
                    pixel_auroc_128=pixels[name].compute(),
                    feature_bytes=model.feature_bytes,
                    backbone_bytes=model.model_bytes,
                    rank=model.effective_rank,
                    bank_size=model.bank_size,
                    **stats,
                )
            )
    thermal.append(dict(index=len(samples), **board_sample()))
    meta = dict(
        shots=args.shots,
        rows=summary,
        thermal=thermal,
        fit=[p.relative_to(data).as_posix() for p in split.fit],
        calibration=[p.relative_to(data).as_posix() for p in split.calibration],
    )
    (output_dir / f"seed-{seed}.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "models", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--shots", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for existing in args.out.glob("seed-*.json"):
            if len(json.loads(existing.read_text())["fit"]) != args.shots:
                parser.error("use a separate output directory for each shot count")
        for seed in args.seeds:
            if (args.out / f"seed-{seed}.json").exists():
                parser.error(f"seed {seed} already completed in {args.out}")
            with TemporaryDirectory(dir=args.out) as temp:
                stage = Path(temp)
                run(args, seed, stage)
                for filename in (f"seed-{seed}-images.csv", f"seed-{seed}.json"):
                    (stage / filename).replace(args.out / filename)

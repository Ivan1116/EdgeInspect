"""Run reproducible few-shot quality and deployment benchmarks."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from .data import (
    DEFAULT_CALIBRATION_COUNT,
    DEFAULT_CATEGORIES,
    DEFAULT_QUANTILE,
    DEFAULT_SEEDS,
    DEFAULT_SHOTS,
    DEMO_MARKER,
    fewshot_split,
    fit_and_calibrate,
    load_image,
    load_mask,
    make_demo_dataset,
    test_samples,
)
from .metrics import PixelAUROC, image_auroc
from .report import write_reports, write_rows


EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6")
PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class Configuration:
    method: str
    backbone: str
    resolution: int
    rank: int | None = None
    coreset: float | None = None


def experiment_matrix(
    suite: str, experiments: list[str], resolutions: list[int] | None = None
) -> dict[Configuration, tuple[str, ...]]:
    if suite == "smoke":
        sizes = (84, 112)
        ranks = (4, 8, 16)
        subspace_backbones = ("demo",)
        patchcore_backbones = ("demo",)
    elif suite == "portable":
        sizes = (112, 168)
        ranks = (8, 16, 32)
        subspace_backbones = ("dinov2-small",)
        patchcore_backbones = ("resnet18",)
    else:
        sizes = (224, 336)
        ranks = (16, 32, 64, 128)
        subspace_backbones = ("dinov2-small", "dinov2-base")
        patchcore_backbones = ("wide_resnet50_2", "resnet18")
    if resolutions:
        sizes = tuple(dict.fromkeys(resolutions))

    selected = set(experiments)
    main_rank = {"smoke": 8, "portable": 16, "full": 64}[suite]
    main_coreset = 0.1
    subspace = subspace_backbones[0]
    patchcore = patchcore_backbones[0]
    variants = defaultdict(set)

    def add(experiment, method, backbone, resolution, rank=None, coreset=None):
        if experiment in selected:
            config = Configuration(method, backbone, resolution, rank, coreset)
            variants[config].add(experiment)

    for experiment in ("E1", "E2"):
        add(experiment, "subspace", subspace, sizes[0], rank=main_rank)
        add(experiment, "patchcore", patchcore, sizes[0], coreset=main_coreset)
    for rank in ranks:
        add("E3", "subspace", subspace, sizes[0], rank=rank)
    for ratio in (0.025, 0.05, 0.1, 0.25):
        add("E4", "patchcore", patchcore, sizes[0], coreset=ratio)
    for resolution in sizes:
        for backbone in subspace_backbones:
            add("E5", "subspace", backbone, resolution, rank=main_rank)
        for backbone in patchcore_backbones:
            add("E5", "patchcore", backbone, resolution, coreset=main_coreset)
        add("E6", "subspace", subspace, resolution, rank=main_rank)
        edge_cnn = "demo" if suite == "smoke" else "resnet18"
        add("E6", "patchcore", edge_cnn, resolution, coreset=main_coreset)
    return {config: tuple(sorted(ids)) for config, ids in variants.items()}


def _selected_samples(samples, limit):
    if limit is None:
        return samples
    good = [sample for sample in samples if sample.label == 0][:limit]
    groups = defaultdict(deque)
    for sample in samples:
        if sample.label == 1:
            groups[sample.defect].append(sample)
    anomalies = []
    while groups and len(anomalies) < limit:
        for defect, images in list(groups.items()):
            anomalies.append(images.popleft())
            if not images:
                del groups[defect]
            if len(anomalies) == limit:
                break
    return tuple(good + anomalies)


def _ms(start, end):
    return (end - start) * 1000


def _percentile(values, q):
    return float(np.percentile(values, q))


def _rss_bytes():
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximum if sys.platform == "darwin" else maximum * 1024


def _hardware_details(device, threads):
    board = None
    for path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            board = Path(path).read_bytes().decode(errors="replace").strip("\x00\r\n")
            break
        except OSError:
            continue
    details = {
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor() or None,
        "board": board,
        "logical_cpus": os.cpu_count(),
        "threads": threads,
        "python": platform.python_version(),
        "batch_size": 1,
        "accelerator": None,
        "torch": None,
    }
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        details["torch"] = str(torch.__version__)
        if device.startswith("cuda"):
            properties = torch.cuda.get_device_properties(device)
            details["accelerator"] = properties.name
            details["accelerator_memory_bytes"] = properties.total_memory
            details["cuda"] = torch.version.cuda
    return details


def _fixed_grid(heatmap, mask, side):
    if side == 0:
        return heatmap, mask
    size = (side, side)
    heatmap = np.asarray(
        Image.fromarray(np.asarray(heatmap, dtype=np.float32)).resize(
            size, Image.Resampling.BILINEAR
        )
    )
    if mask is not None:
        mask = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
    return heatmap, mask


def _work(job):
    from .models import Detector

    config = job["config"]
    root = Path(job["data"])
    category = job["category"]
    seed = job["seed"]
    shots = job["shots"]
    device = job["device"]
    threads = job["threads"]
    split = fewshot_split(root, category, shots, seed, job["calibration_count"])
    baseline_rss = _rss_bytes()

    if config["backbone"] != "demo":
        import torch

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
    detector = Detector(
        config["method"],
        config["backbone"],
        config["resolution"],
        rank=config["rank"] if config["rank"] is not None else 64,
        coreset=config["coreset"] if config["coreset"] is not None else 0.1,
        device=device,
        seed=seed,
    )

    started = perf_counter()
    threshold = fit_and_calibrate(detector, split, job["calibration_quantile"])
    fit_calibration_ms = _ms(started, perf_counter())
    warm = load_image(split.calibration[0])
    for _ in range(job["warmup"]):
        detector.predict(warm)
    del warm

    cuda = sys.modules.get("torch").cuda if device.startswith("cuda") else None
    if cuda is not None:
        cuda.reset_peak_memory_stats(device)

    samples = _selected_samples(test_samples(root, category), job["max_test_per_label"])
    labels, scores = [], []
    inference, end_to_end, backbone, scoring, postprocess, decode = [], [], [], [], [], []
    peak_rss = _rss_bytes()
    peak_cuda = None
    peak_cuda_reserved = None
    scratch = Path(job["scratch"]) if job["scratch"] else None
    pixel_context = nullcontext() if job["skip_pixel"] else PixelAUROC(scratch)
    with pixel_context as pixels:
        for sample in samples:
            start = perf_counter()
            image = load_image(sample.image)
            decoded = perf_counter()
            output = detector.predict(image)
            end = perf_counter()

            inference.append(_ms(decoded, end))
            end_to_end.append(_ms(start, end))
            decode.append(_ms(start, decoded))
            backbone.append(output.backbone_ms)
            scoring.append(output.scoring_ms)
            postprocess.append(getattr(output, "postprocess_ms", 0.0))
            scores.append(float(output.score))
            labels.append(sample.label)
            peak_rss = max(peak_rss, _rss_bytes())

            if pixels is not None:
                mask = load_mask(sample.mask, image.size) if sample.mask else None
                pixels.add(*_fixed_grid(output.heatmap, mask, job["pixel_resolution"]))
        if cuda is not None:
            peak_cuda = cuda.max_memory_allocated(device)
            peak_cuda_reserved = cuda.max_memory_reserved(device)
        pixel_auc = pixels.compute() if pixels is not None else None

    image_auc = image_auroc(labels, scores)
    predicted = np.asarray(scores) > threshold
    normal = np.asarray(labels) == 0
    true_positives = int(np.count_nonzero(predicted & ~normal))
    false_positives = int(np.count_nonzero(predicted & normal))
    positives = int(np.count_nonzero(~normal))
    negatives = int(np.count_nonzero(normal))
    total_ms = math.fsum(end_to_end)

    return {
        "run_id": job["run_id"],
        "protocol_version": PROTOCOL_VERSION,
        **config,
        "actual_rank": getattr(detector, "effective_rank", None),
        "actual_coreset_size": getattr(detector, "bank_size", None),
        "experiments": job["experiments"],
        "baseline_scope": "common-protocol",
        "suite": job["suite"],
        "data_mode": job["data_mode"],
        "dataset_fingerprint": job["dataset_fingerprint"],
        "category": category,
        "seed": seed,
        "shots": shots,
        "fit_files": [path.relative_to(root).as_posix() for path in split.fit],
        "calibration_files": [path.relative_to(root).as_posix() for path in split.calibration],
        "threshold": threshold,
        "threshold_comparison": ">",
        "threshold_source": "held-out normal train, higher empirical quantile",
        "calibration_quantile": job["calibration_quantile"],
        "test_scope": "full" if job["max_test_per_label"] is None else "limited",
        "max_test_per_label": job["max_test_per_label"],
        "test_files": (
            [sample.image.relative_to(root).as_posix() for sample in samples]
            if job["max_test_per_label"] is not None else None
        ),
        "pixel_grid": (
            None if job["skip_pixel"] else job["pixel_resolution"] or "native"
        ),
        "test_count": len(samples),
        "test_defect_count": positives,
        "test_normal_count": negatives,
        "tp": true_positives,
        "fp": false_positives,
        "fn": positives - true_positives,
        "tn": negatives - false_positives,
        "image_auroc": image_auc,
        "pixel_auroc": pixel_auc,
        "defect_recall": true_positives / positives if positives else None,
        "false_positive_rate": false_positives / negatives if negatives else None,
        "inference_p50_ms": _percentile(inference, 50),
        "inference_p95_ms": _percentile(inference, 95),
        "e2e_p50_ms": _percentile(end_to_end, 50),
        "e2e_p95_ms": _percentile(end_to_end, 95),
        "decode_p50_ms": _percentile(decode, 50),
        "backbone_p50_ms": _percentile(backbone, 50),
        "scoring_p50_ms": _percentile(scoring, 50),
        "postprocess_p50_ms": _percentile(postprocess, 50),
        "fit_calibration_ms": fit_calibration_ms,
        "throughput_img_per_s": len(samples) * 1000 / total_ms if total_ms else None,
        "peak_rss_bytes": peak_rss,
        "peak_rss_scope": "worker process through model fitting and inference",
        "baseline_rss_bytes": baseline_rss,
        "peak_cuda_allocated_bytes": peak_cuda,
        "peak_cuda_reserved_bytes": peak_cuda_reserved,
        "model_bytes": int(detector.model_bytes),
        "feature_bytes": int(detector.feature_bytes),
        "warmup": job["warmup"],
        "hardware": job["hardware"],
        "device": device,
        "hardware_details": _hardware_details(device, threads),
    }


def _isolated_run(job):
    environment = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"
    ):
        environment[name] = str(job["threads"])
    completed = subprocess.run(
        [sys.executable, "-m", "edgead.benchmark", "--worker"],
        input=json.dumps(job),
        text=True,
        stdout=subprocess.PIPE,
        check=False,
        env=environment,
    )
    if completed.returncode:
        raise RuntimeError(f"Benchmark worker exited with status {completed.returncode}.")
    return json.loads(completed.stdout)


def _dataset_fingerprint(root, samples, split):
    digest = sha256()
    for path in (*split.fit, *split.calibration, *(sample.image for sample in samples),
                 *(sample.mask for sample in samples if sample.mask is not None)):
        stat = path.stat()
        digest.update(f"{path.relative_to(root).as_posix()}:{stat.st_size}\n".encode())
    return digest.hexdigest()[:16]


def _jobs(args):
    variants = experiment_matrix(args.suite, args.experiments, args.resolutions)
    by_category = {category: test_samples(args.data, category) for category in args.categories}
    details = _hardware_details(args.device, args.threads)
    for category, samples in by_category.items():
        for seed in args.seeds:
            for shots in args.shots:
                split = fewshot_split(args.data, category, shots, seed, args.calibration_count)
                fingerprint = _dataset_fingerprint(args.data, samples, split)
                for config, ids in variants.items():
                    if config.method not in args.methods:
                        continue
                    job = {
                        "protocol_version": PROTOCOL_VERSION,
                        "config": asdict(config),
                        "data_mode": "synthetic" if args.synthetic else "mvtec",
                        "dataset_fingerprint": fingerprint,
                        "category": category,
                        "seed": seed,
                        "shots": shots,
                        "suite": args.suite,
                        "device": args.device,
                        "hardware": args.hardware,
                        "machine": [details["architecture"], details["board"], details["processor"]],
                        "threads": args.threads,
                        "calibration_count": args.calibration_count,
                        "calibration_quantile": args.calibration_quantile,
                        "skip_pixel": args.skip_pixel,
                        "pixel_resolution": args.pixel_resolution,
                        "max_test_per_label": args.max_test_per_label,
                        "warmup": args.warmup,
                    }
                    run_id = sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:20]
                    yield {
                        **job,
                        "run_id": run_id,
                        "experiments": list(ids),
                        "data": str(args.data),
                        "scratch": str(args.scratch) if args.scratch is not None else None,
                    }


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def _nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Expected a non-negative integer.")
    return number


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="MVTec AD root, or synthetic output directory.")
    parser.add_argument("--out", type=Path, default=Path("results/benchmark"))
    parser.add_argument("--suite", choices=("full", "portable", "smoke"), default="full")
    parser.add_argument("--synthetic", action="store_true", help="Generate labeled demo data.")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--methods", nargs="+", choices=("subspace", "patchcore"),
                        default=["subspace", "patchcore"])
    parser.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES))
    parser.add_argument("--shots", nargs="+", type=_positive_int, default=list(DEFAULT_SHOTS))
    parser.add_argument("--seeds", nargs="+", type=_nonnegative_int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--resolutions", nargs="+", type=_positive_int,
                        help="Override the preset model input resolutions.")
    parser.add_argument("--calibration-count", type=_positive_int, default=DEFAULT_CALIBRATION_COUNT)
    parser.add_argument("--calibration-quantile", type=float, default=DEFAULT_QUANTILE)
    parser.add_argument("--pixel-resolution", type=_nonnegative_int, default=0,
                        help="Evaluate on a fixed square pixel grid; 0 uses native masks.")
    parser.add_argument("--skip-pixel", action="store_true", help="Disable pixel AUROC.")
    parser.add_argument("--max-test-per-label", type=_positive_int,
                        help="Explicitly limited test subset, for smoke or diagnostics.")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or an explicit CUDA index.")
    parser.add_argument("--hardware", default=None, help="Observed benchmark platform label.")
    parser.add_argument("--threads", type=_positive_int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--warmup", type=_nonnegative_int, default=3)
    parser.add_argument("--scratch", type=Path, help="Directory for exact pixel-AUROC spooling.")
    parser.add_argument("--resume", action="store_true", help="Preserve and reuse completed rows.")
    parser.add_argument("--plan", action="store_true", help="Print selected configurations and exit.")
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--worker"]:
        job = json.load(sys.stdin)
        with redirect_stdout(sys.stderr):
            row = _work(job)
        print(json.dumps(row, allow_nan=False))
        return 0

    parser = _parser()
    args = parser.parse_args(argv)
    if args.plan:
        for config, ids in experiment_matrix(args.suite, args.experiments, args.resolutions).items():
            if config.method in args.methods:
                print(json.dumps({**asdict(config), "experiments": ids}))
        return 0
    if not args.data:
        if not args.synthetic:
            parser.error("--data is required for a real MVTec AD run.")
        args.data = Path("data/synthetic")
    if args.suite == "smoke" and not args.synthetic:
        parser.error("--suite smoke uses synthetic control features and requires --synthetic.")
    if args.suite == "smoke" and args.device != "cpu":
        parser.error("--suite smoke uses CPU-only synthetic control features.")
    if args.device != "cpu" and not (
        args.device == "cuda" or args.device.startswith("cuda:") and args.device[5:].isdigit()
    ):
        parser.error("--device must be cpu, cuda, or cuda:<index>.")
    if not 0 < args.calibration_quantile <= 1:
        parser.error("--calibration-quantile must lie in (0, 1].")
    if args.scratch is not None and not args.scratch.is_dir():
        parser.error("--scratch must be an existing directory.")
    if args.resolutions:
        if any(size < 28 for size in args.resolutions):
            parser.error("Model resolutions must be at least 28.")
        if "subspace" in args.methods and args.suite != "smoke" and any(
            size % 14 for size in args.resolutions
        ):
            parser.error("DINOv2 resolutions must be multiples of 14.")
    args.hardware = args.hardware or f"{platform.machine().lower()}-{platform.system().lower()}"
    args.data = args.data.resolve()
    args.out = args.out.resolve()
    if args.synthetic:
        make_demo_dataset(args.data, args.categories)
    elif (args.data / DEMO_MARKER).exists() or (args.data.parent / DEMO_MARKER).exists():
        parser.error("A generated dataset requires --synthetic so rows remain correctly labeled.")

    rows_path = args.out / "runs.json"
    if rows_path.exists() and not args.resume:
        parser.error(f"Results already exist at {rows_path}. Use --resume or choose another output.")
    rows = json.loads(rows_path.read_text(encoding="utf-8")) if rows_path.exists() else []
    completed = {row["run_id"]: row for row in rows}
    jobs = list(_jobs(args))
    if not jobs:
        parser.error("No configurations matched the selected experiments and methods.")
    args.out.mkdir(parents=True, exist_ok=True)
    for position, job in enumerate(jobs, 1):
        run_id = job["run_id"]
        if run_id in completed:
            row = completed[run_id]
            experiments = sorted(set(row["experiments"]) | set(job["experiments"]))
            if experiments != row["experiments"]:
                row["experiments"] = experiments
                write_rows(rows, args.out)
            continue
        config = job["config"]
        print(
            f"[{position}/{len(jobs)}] {job['category']} seed={job['seed']} "
            f"{job['shots']}-shot {config['method']}/{config['backbone']} "
            f"{config['resolution']}px rank={config['rank']} coreset={config['coreset']}",
            flush=True,
        )
        row = _isolated_run(job)
        completed[run_id] = row
        rows.append(row)
        write_rows(rows, args.out)
    write_reports(rows, args.out)
    print(f"Saved {len(rows)} runs in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

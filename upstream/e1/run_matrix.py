"""Run or resume the four-class E1 matrix with pinned upstream programs."""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from layout import MODEL, PATCHCORE, ROOT, SOURCE
from summarize import CATEGORIES, SEEDS, SHOTS

HERE = Path(__file__).resolve().parent
COMMITS = {
    SOURCE: "ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7",
    PATCHCORE: "fcaa92f124fb1ad74a7acf56726decd4b27cbcad",
}


def run_logged(command, cwd, env, path):
    print(f"Running {' '.join(map(str, command))}", flush=True)
    with path.open("w") as log:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{command[0]} exited with {result.returncode}. See {path}")


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def patchcore(python, split, shot, seed, env):
    name = f"shot-{shot}-seed-{seed}"
    target = ROOT / "patchcore/runs" / name
    target.parent.mkdir(parents=True, exist_ok=True)

    def check(folder):
        rows = read_csv(folder / "results.csv")
        if set(row["Row Names"] for row in rows) != {"Mean", *("mvtec_" + c for c in CATEGORIES)}:
            raise ValueError(f"Incomplete PatchCore output at {folder}")

    if target.exists():
        check(target)
        return
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp)
        command = [
            python,
            "-u",
            PATCHCORE / "bin/run_patchcore.py",
            "--gpu",
            "0",
            "--seed",
            str(seed),
            "--log_project",
            "runs",
            "--log_group",
            name,
            stage,
            "patch_core",
            "-b",
            "wideresnet50",
            "-le",
            "layer2",
            "-le",
            "layer3",
            "--pretrain_embed_dimension",
            "1024",
            "--target_embed_dimension",
            "1024",
            "--anomaly_scorer_num_nn",
            "1",
            "--patchsize",
            "3",
            "sampler",
            "-p",
            "0.1",
            "approx_greedy_coreset",
            "dataset",
            "--num_workers",
            "2",
            "--resize",
            "256",
            "--imagesize",
            "224",
        ]
        for category in CATEGORIES:
            command.extend(["-d", category])
        run_logged(
            [*command, "mvtec", split],
            PATCHCORE,
            {**env, "PYTHONPATH": str(PATCHCORE / "src")},
            target.parent.parent / (name + ".log"),
        )
        folder = stage / "runs" / name
        check(folder)
        folder.rename(target)


def subspace(python, split, shot, seed, category, resolution, env):
    name = f"{category}-shot-{shot}-seed-{seed}"
    target = ROOT / "subspacead" / str(resolution) / name
    target.parent.mkdir(parents=True, exist_ok=True)

    def check(folder):
        (csv_path,) = folder.rglob("benchmark_results.csv")
        (row,) = read_csv(csv_path)
        if row["Category"] != category or int(row["Seed"]) != seed:
            raise ValueError(f"Wrong SubspaceAD result at {csv_path}")
        for key in ("Image AUROC", "Pixel AUROC"):
            if not 0 <= float(row[key]) <= 1:
                raise ValueError(f"Invalid {key} at {csv_path}")

    if target.exists():
        check(target)
        return
    log = target.parent / (name + ".log")
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        if resolution == 336:
            command = [
                python,
                "-u",
                SOURCE / "main.py",
                "--dataset_name",
                "mvtec_ad",
                "--dataset_path",
                split,
                "--categories",
                category,
                "--image_res",
                "336",
                "--k_shot",
                str(shot),
                "--layers=-12,-13,-14,-15,-16,-17,-18",
                "--agg_method",
                "mean",
                "--model_ckpt",
                MODEL,
                "--aug_count",
                "30",
                "--pca_ev",
                "0.99",
                "--seed",
                str(seed),
                "--outdir",
                stage,
            ]
        else:
            command = [
                python,
                HERE / "subspace_runner.py",
                str(resolution),
                str(shot),
                str(seed),
                category,
                stage,
            ]
        run_logged(command, SOURCE, {**env, "PYTHONPATH": str(SOURCE / "src")}, log)
        check(stage)
        manifest = json.loads((split / "split.json").read_text())
        item = next(r for r in manifest["splits"] if r["category"] == category)
        content = log.read_text()
        if f"Evaluating on {len(item['test_images'])} test images" not in content or not all(
            f": {Path(f).name}\n" in content for f in item["fit_files"]
        ):
            raise ValueError(f"Upstream image selection differs from {split}: see {log}")
        log.rename(stage / "stdout.log")
        stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("subspacead", "patchcore"))
    parser.add_argument("--shots", nargs="+", choices=SHOTS, type=int, default=SHOTS)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    parser.add_argument(
        "--resolutions", nargs="+", type=int, choices=(336, 672), default=(336, 672)
    )
    args = parser.parse_args()
    source = SOURCE if args.method == "subspacead" else PATCHCORE
    commit = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMITS[source]:
        parser.error(f"{source} requires revision {COMMITS[source]}")
    env = {
        **os.environ,
        "E1_WORKDIR": str(ROOT),
        "OPENBLAS_NUM_THREADS": "4",
        "OMP_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
    }
    with (ROOT / f".{args.method}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for shot in args.shots:
            for seed in args.seeds:
                split = ROOT / "splits" / f"shot-{shot}" / f"seed-{seed}"
                if not (split / "split.json").is_file():
                    parser.error(
                        f"Missing common split at {split}. Run upstream.prepare_split first."
                    )
                if args.method == "patchcore":
                    patchcore(sys.executable, split, shot, seed, env)
                else:
                    for category in CATEGORIES:
                        for resolution in args.resolutions:
                            subspace(sys.executable, split, shot, seed, category, resolution, env)


if __name__ == "__main__":
    main()

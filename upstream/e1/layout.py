"""Paths shared by the official E1 matrix tools. All outputs live in E1_WORKDIR."""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("E1_WORKDIR", PROJECT / "results/local/e1")).expanduser().resolve()
RUNTIME = ROOT / ".runtime"
SOURCE = RUNTIME / "SubspaceAD"
PATCHCORE = RUNTIME / "patchcore-inspection"
MODEL = RUNTIME / "models/dinov2-with-registers-giant"

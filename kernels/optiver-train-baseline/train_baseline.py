"""Thin Kaggle kernel wrapper for baseline training."""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import subprocess


REPO_URL = os.environ.get(
    "OPTIVER_REPO_URL",
    "https://github.com/AMYFYJ/optiver-trading-at-the-close.git",
)
REPO_DIR = Path("/kaggle/working/optiver-trading-at-the-close")


if not REPO_DIR.exists():
    subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)

runpy.run_path(str(REPO_DIR / "notebooks" / "01_train_baseline.py"), run_name="__main__")

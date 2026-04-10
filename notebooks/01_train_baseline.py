"""Kaggle notebook entrypoint for baseline model training."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


REPO_URL = "https://github.com/AMYFYJ/optiver-trading-at-the-close.git"
REPO_DIR = Path("/kaggle/working/optiver-trading-at-the-close")


def ensure_repo_source() -> None:
    try:
        import optiver_at_close  # noqa: F401
        return
    except ImportError:
        pass

    local_src = Path.cwd() / "src"
    if local_src.exists():
        sys.path.insert(0, str(local_src))
        return

    if not REPO_DIR.exists():
        subprocess.run(["git", "clone", os.environ.get("OPTIVER_REPO_URL", REPO_URL), str(REPO_DIR)], check=True)
    sys.path.insert(0, str(REPO_DIR / "src"))


ensure_repo_source()

from optiver_at_close.training import run_training


CONFIG_PATH = Path(os.environ.get("OPTIVER_CONFIG", str(REPO_DIR / "configs" / "baseline.yaml")))
INPUT_ROOT = Path(os.environ.get("OPTIVER_INPUT_ROOT", "/kaggle/input/optiver-trading-at-the-close"))
OUTPUT_ROOT = Path(os.environ.get("OPTIVER_OUTPUT_ROOT", "/kaggle/working/optiver-artifacts"))


if __name__ == "__main__":
    summary = run_training(
        config_path=CONFIG_PATH,
        input_root=INPUT_ROOT,
        output_root=OUTPUT_ROOT,
    )
    print(json.dumps(summary, indent=2))

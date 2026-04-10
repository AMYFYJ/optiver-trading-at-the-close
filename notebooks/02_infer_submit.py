"""Kaggle notebook entrypoint for iterative inference and submission."""

from __future__ import annotations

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

from optiver_at_close.inference import run_iter_test


def make_env():
    try:
        import optiver2023

        return optiver2023.make_env()
    except ImportError:
        from public_timeseries_testing_util import make_env as local_make_env

        return local_make_env()


BUNDLE_PATH = Path(os.environ.get("OPTIVER_BUNDLE_PATH", "/kaggle/input/optiver-artifacts/baseline_bundle.joblib"))
CONFIG_PATH = Path(os.environ.get("OPTIVER_CONFIG", str(REPO_DIR / "configs" / "baseline.yaml")))


if __name__ == "__main__":
    run_iter_test(
        env=make_env(),
        bundle_path=BUNDLE_PATH,
        config_path=CONFIG_PATH,
    )

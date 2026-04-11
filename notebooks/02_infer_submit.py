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

from optiver_at_close.inference import run_batch_inference, run_iter_test


def make_env():
    try:
        import optiver2023

        return optiver2023.make_env()
    except Exception:
        return None


BUNDLE_PATH = Path(os.environ.get("OPTIVER_BUNDLE_PATH", "/kaggle/input/optiver-artifacts/baseline_bundle.joblib"))
CONFIG_PATH = Path(os.environ.get("OPTIVER_CONFIG", str(REPO_DIR / "configs" / "baseline.yaml")))
INPUT_ROOT = Path(os.environ.get("OPTIVER_INPUT_ROOT", "/kaggle/input/competitions/optiver-trading-at-the-close"))
OUTPUT_PATH = Path(os.environ.get("OPTIVER_OUTPUT_PATH", "/kaggle/working/output/submission.csv"))


if __name__ == "__main__":
    env = make_env()
    if env is not None:
        run_iter_test(
            env=env,
            bundle_path=BUNDLE_PATH,
            config_path=CONFIG_PATH,
        )
    else:
        output_path = run_batch_inference(
            bundle_path=BUNDLE_PATH,
            input_root=INPUT_ROOT,
            output_path=OUTPUT_PATH,
            config_path=CONFIG_PATH,
        )
        print(f"Wrote fallback batch submission to {output_path}")

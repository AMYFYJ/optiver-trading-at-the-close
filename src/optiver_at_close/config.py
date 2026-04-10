"""Config loading helpers."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from optiver_at_close.constants import COMPETITION_SLUG


DEFAULT_CONFIG: dict[str, Any] = {
    "competition": {
        "slug": COMPETITION_SLUG,
        "train_file": "train.csv",
        "test_file": "test.csv",
        "sample_submission_file": "sample_submission.csv",
    },
    "runtime": {
        "kaggle_only": True,
        "preferred_accelerator": "cpu",
        "internet_enabled": True,
    },
    "cv": {
        "strategy": "grouped_time_series",
        "group_column": "date_id",
        "n_folds": 4,
        "valid_days": 20,
        "gap_days": 2,
        "min_train_days": 60,
    },
    "model": {
        "family": "lightgbm",
        "objective": "regression_l1",
        "metric": "mae",
        "learning_rate": 0.03,
        "n_estimators": 1500,
        "num_leaves": 255,
        "max_depth": -1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "min_child_samples": 64,
        "random_state": 7,
        "n_jobs": -1,
        "verbose": -1,
    },
    "features": {
        "max_train_days": 180,
        "base_order_book": True,
        "imbalance_features": True,
        "cross_sectional_ranks": True,
        "stock_lags": True,
        "rolling_windows": True,
        "lag_windows": [1, 3, 6],
        "rolling_windows_sizes": [3, 6],
    },
    "inference": {
        "iterative_api": True,
        "cache_history": True,
        "use_revealed_targets": True,
        "postprocess_zero_sum": False,
        "max_history_rows_per_stock": 32,
    },
}


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    if path is None:
        return deepcopy(DEFAULT_CONFIG)

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as fh:
        user_config = yaml.safe_load(fh) or {}
    return _deep_merge(DEFAULT_CONFIG, user_config)

"""Training pipeline for the baseline LightGBM model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from optiver_at_close.config import load_config
from optiver_at_close.constants import DATE_ID_COLUMN, TARGET_COLUMN
from optiver_at_close.cv import make_date_folds
from optiver_at_close.data import downcast_frame, read_competition_csv, resolve_existing_path
from optiver_at_close.features import (
    build_feature_frame,
    compute_stock_target_stats,
    select_feature_columns,
)


def _load_lightgbm():
    import lightgbm as lgb

    return lgb


def _prepare_training_frame(train_path: Path, config: dict[str, Any]) -> pd.DataFrame:
    train = read_competition_csv(train_path)
    train = downcast_frame(train)
    train = train.loc[train[TARGET_COLUMN].notna()].copy()

    max_train_days = config["features"].get("max_train_days")
    if max_train_days:
        unique_dates = sorted(train[DATE_ID_COLUMN].unique())
        keep_dates = unique_dates[-max_train_days:]
        train = train[train[DATE_ID_COLUMN].isin(keep_dates)].copy()
    return train.reset_index(drop=True)


def run_training(
    *,
    config_path: str | Path | None = None,
    input_root: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    config = load_config(config_path)
    lgb = _load_lightgbm()

    input_root = Path(input_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    train_path = resolve_existing_path(
        input_root / config["competition"]["train_file"],
        search_root="/kaggle/input",
    )
    train = _prepare_training_frame(train_path, config)
    unique_dates = sorted(train[DATE_ID_COLUMN].unique().tolist())
    folds = make_date_folds(
        unique_dates,
        n_folds=config["cv"]["n_folds"],
        valid_days=config["cv"]["valid_days"],
        gap_days=config["cv"]["gap_days"],
        min_train_days=config["cv"]["min_train_days"],
    )

    models = []
    fold_summaries = []
    oof_predictions = pd.DataFrame(
        {
            "row_id": train["row_id"],
            "target": train[TARGET_COLUMN],
            "prediction": np.nan,
            DATE_ID_COLUMN: train[DATE_ID_COLUMN],
        }
    )
    feature_columns: list[str] | None = None

    model_params = dict(config["model"])
    model_params.pop("family", None)
    model_params.pop("metric", None)

    for fold in folds:
        train_mask = train[DATE_ID_COLUMN].isin(fold.train_dates)
        valid_mask = train[DATE_ID_COLUMN].isin(fold.valid_dates)
        fold_frame = train.loc[train_mask | valid_mask].copy()
        stock_stats = compute_stock_target_stats(train.loc[train_mask, ["stock_id", TARGET_COLUMN]])
        fold_features = build_feature_frame(
            fold_frame,
            stock_target_stats=stock_stats,
            lag_windows=config["features"]["lag_windows"],
            rolling_windows=config["features"]["rolling_windows_sizes"],
            include_cross_sectional=config["features"]["cross_sectional_ranks"],
            include_stock_lags=config["features"]["stock_lags"],
        )
        fold_features = fold_features.set_index("row_id")

        current_feature_columns = select_feature_columns(fold_features)
        if feature_columns is None:
            feature_columns = current_feature_columns

        train_rows = fold_frame.loc[fold_frame[DATE_ID_COLUMN].isin(fold.train_dates)]
        valid_rows = fold_frame.loc[fold_frame[DATE_ID_COLUMN].isin(fold.valid_dates)]

        x_train = fold_features.loc[train_rows["row_id"], feature_columns].fillna(0.0)
        y_train = train_rows[TARGET_COLUMN]
        x_valid = fold_features.loc[valid_rows["row_id"], feature_columns].fillna(0.0)
        y_valid = valid_rows[TARGET_COLUMN]

        model = lgb.LGBMRegressor(**model_params)
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_valid, y_valid)],
            eval_metric=config["model"]["metric"],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                lgb.log_evaluation(period=100),
            ],
            categorical_feature=["stock_id"],
        )

        predictions = model.predict(x_valid, num_iteration=model.best_iteration_)
        fold_mae = mean_absolute_error(y_valid, predictions)
        valid_index = valid_rows.index
        oof_predictions.loc[valid_index, "prediction"] = predictions
        fold_summaries.append(
            {
                "fold": fold.fold,
                "train_days": len(fold.train_dates),
                "valid_days": len(fold.valid_dates),
                "mae": float(fold_mae),
                "best_iteration": int(model.best_iteration_ or model.n_estimators),
            }
        )
        models.append(model)

    full_stock_stats = compute_stock_target_stats(train[["stock_id", TARGET_COLUMN]])
    overall_mae = mean_absolute_error(
        oof_predictions.loc[oof_predictions["prediction"].notna(), "target"],
        oof_predictions.loc[oof_predictions["prediction"].notna(), "prediction"],
    )

    bundle = {
        "config": config,
        "feature_columns": feature_columns,
        "stock_target_stats": full_stock_stats,
        "models": models,
        "cv_summary": fold_summaries,
    }
    joblib.dump(bundle, output_root / "baseline_bundle.joblib")
    oof_predictions.to_parquet(output_root / "oof_predictions.parquet", index=False)

    summary = {
        "rows": int(len(train)),
        "dates": int(train[DATE_ID_COLUMN].nunique()),
        "folds": fold_summaries,
        "overall_mae": float(overall_mae),
        "artifacts": {
            "bundle": str(output_root / "baseline_bundle.joblib"),
            "oof_predictions": str(output_root / "oof_predictions.parquet"),
        },
    }
    with (output_root / "training_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary

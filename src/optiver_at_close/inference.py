"""Online inference helpers for the Kaggle competition environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from optiver_at_close.config import load_config
from optiver_at_close.constants import BASE_COLUMNS, ROW_ID_COLUMN, TIME_ID_COLUMN
from optiver_at_close.data import read_competition_csv, resolve_existing_path
from optiver_at_close.features import build_feature_frame


def load_bundle(path: str | Path) -> dict[str, Any]:
    bundle_path = resolve_existing_path(path, search_root="/kaggle/input")
    return joblib.load(bundle_path)


def unpack_test_batch(batch: tuple[pd.DataFrame, ...]) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    if len(batch) == 3:
        return batch[0], batch[1], batch[2]
    if len(batch) == 2:
        return batch[0], None, batch[1]
    if len(batch) == 1:
        return batch[0], None, None
    raise ValueError(f"Unexpected iter_test payload of length {len(batch)}")


@dataclass
class OnlineFeatureState:
    stock_target_stats: pd.DataFrame | None = None
    max_history_rows_per_stock: int = 32
    history: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=BASE_COLUMNS))
    revealed_targets: pd.DataFrame = field(default_factory=pd.DataFrame)

    def update_revealed_targets(self, revealed_targets: pd.DataFrame | None) -> None:
        if revealed_targets is None or revealed_targets.empty:
            return
        self.revealed_targets = pd.concat([self.revealed_targets, revealed_targets], ignore_index=True)
        if "stock_id" in self.revealed_targets.columns:
            self.revealed_targets = (
                self.revealed_targets.sort_values(["revealed_date_id", "revealed_time_id", "stock_id"])
                .groupby("stock_id", group_keys=False)
                .tail(self.max_history_rows_per_stock)
                .reset_index(drop=True)
            )

    def update_history(self, batch: pd.DataFrame) -> None:
        history_columns = [column for column in BASE_COLUMNS if column in batch.columns]
        new_rows = batch[history_columns].copy()
        if self.history.empty:
            self.history = new_rows.reset_index(drop=True)
        else:
            self.history = pd.concat([self.history, new_rows], ignore_index=True)
        self.history = (
            self.history.sort_values(["stock_id", "date_id", "seconds_in_bucket", "time_id"])
            .groupby("stock_id", group_keys=False)
            .tail(self.max_history_rows_per_stock)
            .reset_index(drop=True)
        )

    def build_batch_features(
        self,
        batch: pd.DataFrame,
        *,
        lag_windows: list[int],
        rolling_windows: list[int],
        include_cross_sectional: bool,
        include_stock_lags: bool,
    ) -> pd.DataFrame:
        current = batch.copy()
        current["__is_current_batch"] = 1
        if self.history.empty:
            joined = current
        else:
            history = self.history.copy()
            history["__is_current_batch"] = 0
            joined = pd.concat([history, current], ignore_index=True, sort=False)
        featured = build_feature_frame(
            joined,
            stock_target_stats=self.stock_target_stats,
            lag_windows=lag_windows,
            rolling_windows=rolling_windows,
            include_cross_sectional=include_cross_sectional,
            include_stock_lags=include_stock_lags,
        )
        current_features = featured.loc[featured["__is_current_batch"] == 1].copy()
        current_features = current_features.set_index(ROW_ID_COLUMN).loc[batch[ROW_ID_COLUMN]].reset_index()
        return current_features


class OnlinePredictor:
    def __init__(self, bundle: dict[str, Any]):
        self.bundle = bundle
        self.config = bundle["config"]
        self.models = bundle["models"]
        self.feature_columns = bundle["feature_columns"]
        self.state = OnlineFeatureState(
            stock_target_stats=bundle.get("stock_target_stats"),
            max_history_rows_per_stock=self.config["inference"]["max_history_rows_per_stock"],
        )

    def _predict_array(self, features: pd.DataFrame) -> np.ndarray:
        matrix = features[self.feature_columns].fillna(0.0)
        fold_predictions = [model.predict(matrix, num_iteration=getattr(model, "best_iteration_", None)) for model in self.models]
        predictions = np.mean(np.vstack(fold_predictions), axis=0)
        return predictions.astype(np.float32)

    def predict(self, batch: pd.DataFrame, revealed_targets: pd.DataFrame | None = None) -> pd.DataFrame:
        self.state.update_revealed_targets(revealed_targets)
        feature_frame = self.state.build_batch_features(
            batch,
            lag_windows=self.config["features"]["lag_windows"],
            rolling_windows=self.config["features"]["rolling_windows_sizes"],
            include_cross_sectional=self.config["features"]["cross_sectional_ranks"],
            include_stock_lags=self.config["features"]["stock_lags"],
        )
        predictions = self._predict_array(feature_frame)
        output = pd.DataFrame(
            {
                TIME_ID_COLUMN: batch[TIME_ID_COLUMN].to_numpy(),
                ROW_ID_COLUMN: batch[ROW_ID_COLUMN].to_numpy(),
                "target": predictions,
            }
        )
        if self.config["inference"]["postprocess_zero_sum"]:
            output["target"] = output["target"] - output.groupby(TIME_ID_COLUMN)["target"].transform("mean")
        self.state.update_history(batch)
        return output


def run_iter_test(
    *,
    env: Any,
    bundle_path: str | Path,
    config_path: str | Path | None = None,
) -> None:
    bundle = load_bundle(bundle_path)
    if config_path is not None:
        bundle["config"] = load_config(config_path)
    predictor = OnlinePredictor(bundle)
    for batch in env.iter_test():
        test_df, revealed_targets, sample_prediction = unpack_test_batch(batch)
        predictions = predictor.predict(test_df, revealed_targets)
        if sample_prediction is not None:
            predictions = predictions[sample_prediction.columns.tolist()]
        env.predict(predictions)


def run_batch_inference(
    *,
    bundle_path: str | Path,
    input_root: str | Path,
    output_path: str | Path,
    config_path: str | Path | None = None,
) -> Path:
    bundle = load_bundle(bundle_path)
    if config_path is not None:
        bundle["config"] = load_config(config_path)
    predictor = OnlinePredictor(bundle)

    input_root = Path(input_root)
    search_roots = ["/kaggle/input", input_root]

    def resolve_any(candidates: list[Path]) -> Path:
        for candidate in candidates:
            for search_root in search_roots:
                try:
                    return resolve_existing_path(candidate, search_root=search_root)
                except FileNotFoundError:
                    continue
        raise FileNotFoundError(f"Unable to resolve any of: {candidates}")

    test_path = resolve_any(
        [
            input_root / "example_test_files" / "test.csv",
            input_root / "test.csv",
        ]
    )
    sample_path = resolve_any(
        [
            input_root / "example_test_files" / "sample_submission.csv",
            input_root / "sample_submission.csv",
        ]
    )

    test_frame = read_competition_csv(test_path)
    sample_submission = read_competition_csv(sample_path)

    predictions = []
    for _, batch in test_frame.groupby(TIME_ID_COLUMN, sort=True):
        predictions.append(predictor.predict(batch.reset_index(drop=True)))

    output = pd.concat(predictions, ignore_index=True)
    output = output[sample_submission.columns.tolist()]

    output_path = Path(output_path)
    if str(output_path.parent) not in ("", "."):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output_path

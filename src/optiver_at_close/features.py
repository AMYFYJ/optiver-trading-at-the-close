"""Feature engineering shared by offline training and online inference."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from optiver_at_close.constants import (
    DATE_ID_COLUMN,
    EXCLUDE_FEATURE_COLUMNS,
    PRICE_COLUMNS,
    ROW_ID_COLUMN,
    SECONDS_COLUMN,
    SIZE_COLUMNS,
    STOCK_ID_COLUMN,
    TARGET_COLUMN,
    TIME_ID_COLUMN,
)


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def compute_stock_target_stats(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(STOCK_ID_COLUMN)[TARGET_COLUMN].agg(["mean", "std"]).reset_index()
    grouped.columns = [STOCK_ID_COLUMN, "stock_target_mean", "stock_target_std"]
    grouped["stock_target_std"] = grouped["stock_target_std"].fillna(0.0)
    return grouped


def _add_base_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["imbalance_buy_sell_flag"] = frame["imbalance_buy_sell_flag"].fillna(0).astype(np.int8)

    frame["mid_price"] = (frame["ask_price"] + frame["bid_price"]) / 2.0
    frame["spread"] = frame["ask_price"] - frame["bid_price"]
    frame["signed_imbalance_size"] = frame["imbalance_size"] * frame["imbalance_buy_sell_flag"]
    frame["size_sum"] = frame["bid_size"] + frame["ask_size"]
    frame["size_imbalance"] = safe_divide(frame["bid_size"] - frame["ask_size"], frame["size_sum"])
    frame["matched_imbalance"] = safe_divide(
        frame["imbalance_size"] - frame["matched_size"],
        frame["imbalance_size"] + frame["matched_size"],
    )
    frame["price_pressure"] = safe_divide(
        (frame["ask_price"] * frame["bid_size"]) - (frame["bid_price"] * frame["ask_size"]),
        frame["size_sum"],
    )
    frame["market_urgency"] = frame["spread"] * frame["size_imbalance"]
    frame["reference_wap_diff"] = frame["reference_price"] - frame["wap"]
    frame["near_far_diff"] = frame["near_price"] - frame["far_price"]
    frame["far_reference_diff"] = frame["far_price"] - frame["reference_price"]
    frame["near_reference_diff"] = frame["near_price"] - frame["reference_price"]
    frame["seconds_norm"] = frame[SECONDS_COLUMN] / 540.0
    frame["minute_bucket"] = (frame[SECONDS_COLUMN] // 60).astype(np.int8)
    frame["imbalance_size_log"] = np.log1p(frame["imbalance_size"].clip(lower=0))
    frame["matched_size_log"] = np.log1p(frame["matched_size"].clip(lower=0))
    frame["bid_size_log"] = np.log1p(frame["bid_size"].clip(lower=0))
    frame["ask_size_log"] = np.log1p(frame["ask_size"].clip(lower=0))
    frame["spread_over_wap"] = safe_divide(frame["spread"], frame["wap"])
    return frame


def _add_cross_sectional_features(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    frame = frame.copy()
    for column in columns:
        frame[f"{column}_rank"] = frame.groupby(TIME_ID_COLUMN)[column].rank(method="average", pct=True)
        frame[f"{column}_demean"] = frame[column] - frame.groupby(TIME_ID_COLUMN)[column].transform("mean")
    return frame


def _add_stock_lag_features(
    frame: pd.DataFrame,
    *,
    lag_windows: Iterable[int],
    rolling_windows: Iterable[int],
) -> pd.DataFrame:
    frame = frame.copy()
    sort_columns = [STOCK_ID_COLUMN, DATE_ID_COLUMN, SECONDS_COLUMN]
    frame = frame.sort_values(sort_columns).reset_index(drop=True)
    grouped = frame.groupby(STOCK_ID_COLUMN, sort=False)

    lag_columns = [
        "wap",
        "reference_price",
        "imbalance_size",
        "matched_size",
        "bid_size",
        "ask_size",
        "signed_imbalance_size",
        "spread",
    ]
    for column in lag_columns:
        for lag in lag_windows:
            shifted = grouped[column].shift(lag)
            frame[f"{column}_lag_{lag}"] = shifted
            frame[f"{column}_diff_{lag}"] = frame[column] - shifted

    rolling_columns = ["wap", "signed_imbalance_size", "size_imbalance"]
    for column in rolling_columns:
        history = grouped[column].shift(1)
        for window in rolling_windows:
            frame[f"{column}_roll_mean_{window}"] = history.rolling(window).mean().reset_index(level=0, drop=True)
            frame[f"{column}_roll_std_{window}"] = history.rolling(window).std().reset_index(level=0, drop=True)
    return frame


def build_feature_frame(
    frame: pd.DataFrame,
    *,
    stock_target_stats: pd.DataFrame | None = None,
    lag_windows: Iterable[int] = (1, 3, 6),
    rolling_windows: Iterable[int] = (3, 6),
    include_cross_sectional: bool = True,
    include_stock_lags: bool = True,
) -> pd.DataFrame:
    features = _add_base_features(frame)
    if include_cross_sectional:
        features = _add_cross_sectional_features(
            features,
            columns=["wap", "spread", "imbalance_size", "signed_imbalance_size", "matched_size"],
        )
    if include_stock_lags:
        features = _add_stock_lag_features(
            features,
            lag_windows=lag_windows,
            rolling_windows=rolling_windows,
        )

    if stock_target_stats is not None:
        features = features.merge(stock_target_stats, on=STOCK_ID_COLUMN, how="left")

    for column in PRICE_COLUMNS + SIZE_COLUMNS:
        if column in features:
            features[column] = features[column].astype(np.float32)
    return features


def select_feature_columns(frame: pd.DataFrame) -> list[str]:
    feature_columns = []
    for column in frame.columns:
        if column in EXCLUDE_FEATURE_COLUMNS:
            continue
        if frame[column].dtype == object:
            continue
        feature_columns.append(column)
    return feature_columns

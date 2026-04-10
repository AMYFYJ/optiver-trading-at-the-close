"""Competition-wide constants."""

from __future__ import annotations


COMPETITION_SLUG = "optiver-trading-at-the-close"
TARGET_COLUMN = "target"
ROW_ID_COLUMN = "row_id"
TIME_ID_COLUMN = "time_id"
DATE_ID_COLUMN = "date_id"
STOCK_ID_COLUMN = "stock_id"
SECONDS_COLUMN = "seconds_in_bucket"

PRICE_COLUMNS = [
    "reference_price",
    "far_price",
    "near_price",
    "bid_price",
    "ask_price",
    "wap",
]

SIZE_COLUMNS = [
    "imbalance_size",
    "matched_size",
    "bid_size",
    "ask_size",
]

BASE_COLUMNS = [
    STOCK_ID_COLUMN,
    DATE_ID_COLUMN,
    SECONDS_COLUMN,
    "imbalance_size",
    "imbalance_buy_sell_flag",
    "reference_price",
    "matched_size",
    "far_price",
    "near_price",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "wap",
    TIME_ID_COLUMN,
    ROW_ID_COLUMN,
]

TRAIN_COLUMNS = BASE_COLUMNS + [TARGET_COLUMN]

EXCLUDE_FEATURE_COLUMNS = {
    TARGET_COLUMN,
    ROW_ID_COLUMN,
    "currently_scored",
    "revealed_target",
    "revealed_date_id",
    "revealed_time_id",
    "__is_current_batch",
}


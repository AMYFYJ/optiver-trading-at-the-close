"""Time-aware CV split helpers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FoldSpec:
    fold: int
    train_dates: list[int]
    valid_dates: list[int]


def make_date_folds(
    unique_dates: list[int],
    *,
    n_folds: int,
    valid_days: int,
    gap_days: int,
    min_train_days: int,
) -> list[FoldSpec]:
    if n_folds <= 0:
        raise ValueError("n_folds must be positive")
    if valid_days <= 0:
        raise ValueError("valid_days must be positive")

    dates = sorted(unique_dates)
    total_required = (n_folds * valid_days) + gap_days + min_train_days
    if len(dates) < total_required:
        raise ValueError(
            f"Not enough dates for the requested CV plan: have {len(dates)}, "
            f"need at least {total_required}."
        )

    first_validation_start = len(dates) - (n_folds * valid_days)
    folds: list[FoldSpec] = []
    for fold in range(n_folds):
        valid_start = first_validation_start + (fold * valid_days)
        valid_end = valid_start + valid_days
        train_end = valid_start - gap_days
        train_dates = dates[:train_end]
        valid_dates = dates[valid_start:valid_end]
        if len(train_dates) < min_train_days:
            raise ValueError(
                f"Fold {fold} would have only {len(train_dates)} train days, "
                f"below min_train_days={min_train_days}."
            )
        folds.append(FoldSpec(fold=fold, train_dates=train_dates, valid_dates=valid_dates))
    return folds

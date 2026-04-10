"""Data access helpers for local and Kaggle environments."""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from optiver_at_close.constants import COMPETITION_SLUG


def kaggle_input_root(slug: str = COMPETITION_SLUG) -> Path:
    return Path("/kaggle/input") / slug


def read_competition_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    csv_path = Path(path)
    if csv_path.suffix == ".zip":
        with zipfile.ZipFile(csv_path) as archive:
            first_name = archive.namelist()[0]
            with archive.open(first_name) as fh:
                return pd.read_csv(fh, **kwargs)
    return pd.read_csv(csv_path, **kwargs)


def resolve_existing_path(path: str | Path, *, search_root: str | Path | None = None) -> Path:
    target = Path(path)
    candidates = [target]
    if target.suffix != ".zip":
        candidates.append(target.with_name(f"{target.name}.zip"))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    if search_root is None:
        raise FileNotFoundError(f"Unable to find {target}")

    root = Path(search_root)
    patterns = [target.name]
    if target.suffix != ".zip":
        patterns.append(f"{target.name}.zip")
    for pattern in patterns:
        matches = sorted(root.glob(f"**/{pattern}"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Unable to find {target} under {root}")


def downcast_frame(frame: pd.DataFrame) -> pd.DataFrame:
    reduced = frame.copy()
    for column in reduced.select_dtypes(include=["float64"]).columns:
        reduced[column] = reduced[column].astype(np.float32)
    for column in reduced.select_dtypes(include=["int64"]).columns:
        minimum = reduced[column].min()
        maximum = reduced[column].max()
        if minimum >= np.iinfo(np.int16).min and maximum <= np.iinfo(np.int16).max:
            reduced[column] = reduced[column].astype(np.int16)
        elif minimum >= np.iinfo(np.int32).min and maximum <= np.iinfo(np.int32).max:
            reduced[column] = reduced[column].astype(np.int32)
    return reduced


def save_frame(frame: pd.DataFrame, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix == ".parquet":
        frame.to_parquet(output_path, index=False)
    else:
        frame.to_csv(output_path, index=False)

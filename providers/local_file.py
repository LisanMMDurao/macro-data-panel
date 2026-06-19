"""LocalFileProvider — reads prepared data from local parquet/CSV files.

Used for:
1. Series with lineage="custom": derived/externally prepared data stored in data/custom/
2. Any locally-stored pre-processed series

The file must be in either:
  - Nixtla long format: columns [unique_id, ds, y] (preferred)
  - Wide format: date column + numeric columns per series (auto-detected, converted via WideToLong)
"""

import logging
from pathlib import Path

import pandas as pd

from ..core.provider import DataProvider
from ..core.spec import SeriesSpec
from ..utils.dates import detect_date_column, parse_date_column
from ..utils.io import load_auto
from ..utils.validation import assert_nixtla_schema

log = logging.getLogger(__name__)

_NIXTLA_COLS = {"unique_id", "ds", "y"}


class LocalFileProvider(DataProvider):
    """Read series from a local parquet or CSV file.

    spec.identifier: path to the file (absolute or relative to the working directory).
    start/end: passed as None for custom lineage (the full file is returned as-is).
    """

    name = "local_file"

    def fetch(self, spec: SeriesSpec, start: str | None, end: str | None) -> pd.DataFrame:
        path = Path(spec.identifier)
        if not path.exists():
            log.warning(
                "LocalFileProvider: file not found for %s: %s",
                spec.unique_id, path.resolve(),
            )
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

        try:
            raw = load_auto(path)
        except Exception as exc:
            log.warning("LocalFileProvider: read error for %s: %s", spec.unique_id, exc)
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

        df = self._normalize(raw, spec)

        if start is not None:
            df = df[df["ds"] >= pd.Timestamp(start)]
        if end is not None:
            df = df[df["ds"] <= pd.Timestamp(end)]

        df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        log.debug("LocalFileProvider: loaded %d rows for %s from %s", len(df), spec.unique_id, path)
        return df

    def _normalize(self, df: pd.DataFrame, spec: SeriesSpec) -> pd.DataFrame:
        """Convert raw DataFrame to Nixtla [unique_id, ds, y] format."""
        df = df.copy()

        # Already in Nixtla format
        if _NIXTLA_COLS.issubset(df.columns):
            df["ds"] = parse_date_column(df["ds"])
            df["y"] = pd.to_numeric(df["y"], errors="coerce")
            return df.dropna(subset=["y"]).reset_index(drop=True)

        # Handle DatetimeIndex — convert to column
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            df = df.rename(columns={df.columns[0]: "ds"})

        # Wide format: detect date column and melt
        date_col = detect_date_column(df)
        if date_col is None:
            log.warning(
                "LocalFileProvider: cannot detect date column in %s — returning empty",
                spec.identifier,
            )
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

        df[date_col] = parse_date_column(df[date_col])
        value_cols = [c for c in df.columns if c != date_col]

        # If there's only one value column and it matches unique_id, use spec.unique_id
        if len(value_cols) == 1:
            long = pd.DataFrame({
                "unique_id": spec.unique_id,
                "ds": df[date_col],
                "y": pd.to_numeric(df[value_cols[0]], errors="coerce"),
            })
        else:
            from ..transforms.frequency import WideToLong
            long = WideToLong(date_col=date_col).apply_pandas(df)

        return long.dropna(subset=["y"]).reset_index(drop=True)

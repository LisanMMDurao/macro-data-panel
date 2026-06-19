"""Frequency and format transforms: wide → long (Nixtla melt), resample."""

import logging

import pandas as pd

from .base import Transform
from ..utils.dates import detect_date_column, parse_date_column

log = logging.getLogger(__name__)


class WideToLong(Transform):
    """Convert a wide DataFrame (columns = series, rows = dates) to Nixtla long format.

    Input: DataFrame with a date column (or DatetimeIndex) and one numeric column per series.
    Output: DataFrame with columns [unique_id, ds, y].
    """

    def __init__(self, date_col: str | None = None, force_cpu: bool = False):
        super().__init__(force_cpu=force_cpu)
        self.date_col = date_col  # None → auto-detect

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Handle DatetimeIndex
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            df = df.rename(columns={df.columns[0]: "ds"})
            date_col = "ds"
        else:
            date_col = self.date_col or detect_date_column(df)
            if date_col is None:
                raise ValueError("WideToLong: cannot detect date column — specify date_col explicitly")

        df[date_col] = parse_date_column(df[date_col])

        value_cols = [c for c in df.columns if c != date_col]
        long = df.melt(id_vars=[date_col], value_vars=value_cols, var_name="unique_id", value_name="y")
        long = long.rename(columns={date_col: "ds"})
        long["ds"] = pd.to_datetime(long["ds"])
        long = long.dropna(subset=["y"])
        long = long.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        return long[["unique_id", "ds", "y"]]

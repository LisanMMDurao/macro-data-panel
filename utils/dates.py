"""Date parsing and normalization utilities."""

import logging
from typing import Sequence

import pandas as pd

log = logging.getLogger(__name__)

_DATE_FORMATS = [
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%Y%m%d",
    "%d-%m-%Y",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
]


def strip_timezone(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Remove timezone info, normalize to midnight, and sort."""
    if index.tz is not None:
        index = index.tz_localize(None)
    return index.normalize().sort_values()


def parse_date_column(series: pd.Series, formats: Sequence[str] | None = None) -> pd.Series:
    """Parse a mixed-format date column to datetime64[ns].

    Tries formats in order; falls back to pd.to_datetime with dayfirst=True.
    Handles Unix timestamps (int/float) and Excel serial numbers.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series).dt.tz_localize(None)

    fmts = list(formats) if formats else _DATE_FORMATS

    # Handle numeric: Unix timestamp or Excel serial
    if pd.api.types.is_numeric_dtype(series):
        sample = series.dropna().iloc[0] if not series.dropna().empty else None
        if sample is not None:
            if sample > 20000:  # likely Unix timestamp (seconds since 1970)
                return pd.to_datetime(series, unit="s", errors="coerce")
            else:  # Excel serial (days since 1899-12-30)
                return pd.TimedeltaIndex(series, unit="D") + pd.Timestamp("1899-12-30")

    for fmt in fmts:
        try:
            converted = pd.to_datetime(series, format=fmt, errors="raise")
            if converted.notna().sum() > 0.9 * len(series):
                return converted.dt.tz_localize(None) if converted.dt.tz is not None else converted
        except Exception:
            continue

    # Generic fallback
    converted = pd.to_datetime(series, dayfirst=True, errors="coerce")
    na_count = converted.isna().sum()
    if na_count > 0:
        log.warning("parse_date_column: %d NaT values after parsing", na_count)
    if converted.dt.tz is not None:
        converted = converted.dt.tz_localize(None)
    return converted


def detect_date_column(df: pd.DataFrame) -> str | None:
    """Return the name of the date column in a wide DataFrame, or None."""
    candidates = [
        "ds", "date", "data", "Date", "DATA", "DT", "dt",
        "Date", "index", "periodo", "period", "time", "timestamp",
    ]
    for col in candidates:
        if col in df.columns:
            return col

    # Heuristic: first column with datetime-like content
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            return col
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            try:
                pd.to_datetime(series.dropna().head(5), errors="raise")
                return col
            except Exception:
                pass

    return None


def detect_frequency(df: pd.DataFrame, date_col: str = "ds") -> str:
    """Infer pandas offset string from the median gap between consecutive dates.

    Returns one of: "B", "W", "ME", "QE", "YE", or "irregular".
    Uses median (not mean) to be robust against holiday gaps.
    """
    dates = pd.to_datetime(df[date_col]).sort_values().drop_duplicates()
    diffs = dates.diff().dropna()
    if diffs.empty:
        return "irregular"

    median_days = diffs.median().days + diffs.median().seconds / 86400

    if median_days < 1:
        return "B"          # intraday → treat as business-day
    elif median_days < 3:
        return "B"          # daily / business-day
    elif median_days < 10:
        return "W"          # weekly
    elif median_days < 20:
        return "W"          # biweekly → round to weekly
    elif median_days < 45:
        return "ME"         # monthly
    elif median_days < 120:
        return "QE"         # quarterly
    elif median_days < 500:
        return "YE"         # annual
    else:
        return "irregular"


def filter_business_days(df: pd.DataFrame, date_col: str = "ds", allow_weekend: bool = False) -> pd.DataFrame:
    """Remove weekend rows (Saturday=5, Sunday=6) from a long-format DataFrame.

    Set allow_weekend=True for crypto and FX series that trade on weekends.
    """
    if allow_weekend:
        return df
    mask = pd.to_datetime(df[date_col]).dt.dayofweek < 5
    return df[mask].reset_index(drop=True)

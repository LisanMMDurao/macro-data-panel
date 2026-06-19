"""Panel validation utilities."""

import logging

import pandas as pd

log = logging.getLogger(__name__)

_REQUIRED_COLS = {"unique_id", "ds", "y"}


def assert_nixtla_schema(df: pd.DataFrame, context: str = "") -> None:
    """Raise ValueError if df does not conform to Nixtla [unique_id, ds, y] schema."""
    missing = _REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(
            f"{'[' + context + '] ' if context else ''}DataFrame missing columns: {sorted(missing)}"
        )
    if not pd.api.types.is_datetime64_any_dtype(df["ds"]):
        raise ValueError(
            f"{'[' + context + '] ' if context else ''}'ds' column must be datetime64, got {df['ds'].dtype}"
        )
    if not pd.api.types.is_numeric_dtype(df["y"]):
        raise ValueError(
            f"{'[' + context + '] ' if context else ''}'y' column must be numeric, got {df['y'].dtype}"
        )


def check_coverage(
    df: pd.DataFrame,
    start: str,
    end: str,
    min_coverage: float = 0.5,
) -> dict[str, float]:
    """Return coverage fraction per unique_id between start and end dates.

    Coverage = actual observations / expected business days in [start, end].
    """
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    expected_days = len(pd.bdate_range(start_dt, end_dt))

    if expected_days == 0:
        return {}

    coverage = {}
    for uid, group in df.groupby("unique_id"):
        obs = group["ds"].between(start_dt, end_dt).sum()
        frac = obs / expected_days
        coverage[uid] = round(frac, 4)
        if frac < min_coverage:
            log.warning(
                "Low coverage for %s: %.1f%% (expected ~%d business days)",
                uid, frac * 100, expected_days,
            )

    return coverage


def check_gaps(
    df: pd.DataFrame,
    max_gap_days: int = 30,
) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """Return gaps longer than max_gap_days per unique_id.

    Returns dict mapping unique_id → list of (gap_start, gap_end) tuples.
    """
    gaps: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}

    for uid, group in df.groupby("unique_id"):
        dates = group["ds"].sort_values().reset_index(drop=True)
        diffs = dates.diff().dt.days
        long_gaps = diffs[diffs > max_gap_days]
        if not long_gaps.empty:
            uid_gaps = []
            for idx in long_gaps.index:
                uid_gaps.append((dates.iloc[idx - 1], dates.iloc[idx]))
            gaps[uid] = uid_gaps
            log.warning(
                "%s has %d gap(s) > %d days",
                uid, len(uid_gaps), max_gap_days,
            )

    return gaps

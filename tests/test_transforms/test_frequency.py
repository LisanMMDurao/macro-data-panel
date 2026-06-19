"""Tests for WideToLong transform."""

import pandas as pd
import pytest

from market_panel.transforms.frequency import WideToLong


def test_wide_to_long_basic():
    df = pd.DataFrame({
        "date": pd.date_range("2023-01-02", periods=5, freq="B"),
        "SELIC": [13.75, 13.75, 13.75, 13.75, 13.75],
        "CDI":   [13.65, 13.65, 13.65, 13.65, 13.65],
    })
    result = WideToLong(date_col="date").apply_pandas(df)

    assert set(result.columns) == {"unique_id", "ds", "y"}
    assert set(result["unique_id"].unique()) == {"SELIC", "CDI"}
    assert len(result) == 10  # 5 rows × 2 series


def test_wide_to_long_datetime_index():
    df = pd.DataFrame(
        {"SELIC": [13.75] * 3, "CDI": [13.65] * 3},
        index=pd.date_range("2023-01-02", periods=3, freq="B"),
    )
    result = WideToLong().apply_pandas(df)
    assert len(result) == 6
    assert pd.api.types.is_datetime64_any_dtype(result["ds"])


def test_wide_to_long_drops_nan():
    df = pd.DataFrame({
        "date": pd.date_range("2023-01-02", periods=3, freq="B"),
        "S1": [1.0, None, 3.0],
        "S2": [2.0, 2.0, None],
    })
    result = WideToLong(date_col="date").apply_pandas(df)
    assert not result["y"].isna().any()
    assert len(result) == 4  # 3+3 - 2 NaN rows

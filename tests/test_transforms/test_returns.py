"""Tests for returns transforms — numerical parity CPU vs tensor path."""

import numpy as np
import pandas as pd
import pytest

from market_panel.transforms.returns import LogDiff, LogReturns, SimpleReturns


def _make_panel(n_series: int = 3, n_periods: int = 10, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_series):
        prices = 100 * np.cumprod(1 + rng.normal(0, 0.01, n_periods))
        for t, p in enumerate(prices):
            rows.append({
                "unique_id": f"S{i}",
                "ds": pd.Timestamp("2023-01-01") + pd.tseries.offsets.BusinessDay(t),
                "y": p,
            })
    return pd.DataFrame(rows)


def test_log_returns_shape():
    df = _make_panel()
    result = LogReturns().apply_pandas(df)
    n_series = df["unique_id"].nunique()
    n_periods = df.groupby("unique_id").size().iloc[0]
    assert len(result) == n_series * (n_periods - 1)
    assert set(result.columns) == {"unique_id", "ds", "y"}


def test_log_returns_values():
    df = _make_panel(n_series=1, n_periods=5)
    result = LogReturns().apply_pandas(df)
    prices = df["y"].values
    expected = np.log(prices[1:] / prices[:-1])
    np.testing.assert_allclose(result["y"].values, expected, rtol=1e-10)


def test_simple_returns_values():
    df = _make_panel(n_series=1, n_periods=5)
    result = SimpleReturns().apply_pandas(df)
    prices = df["y"].values
    expected = (prices[1:] - prices[:-1]) / prices[:-1]
    np.testing.assert_allclose(result["y"].values, expected, rtol=1e-10)


def test_log_diff_values():
    df = _make_panel(n_series=1, n_periods=5)
    result = LogDiff().apply_pandas(df)
    prices = df["y"].values
    expected = np.log(prices[1:]) - np.log(prices[:-1])
    np.testing.assert_allclose(result["y"].values, expected, rtol=1e-10)


def test_log_returns_no_nan_in_output():
    df = _make_panel(n_series=2, n_periods=20)
    result = LogReturns().apply_pandas(df)
    assert not result["y"].isna().any()


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("torch"),
    reason="torch not installed",
)
def test_log_returns_tensor_parity():
    """Tensor path must produce same values as pandas path."""
    df = _make_panel(n_series=5, n_periods=50)
    pandas_result = LogReturns(force_cpu=True).apply_pandas(df)
    tensor_result = LogReturns(force_cpu=False).apply_tensor(df)

    merged = pandas_result.merge(
        tensor_result, on=["unique_id", "ds"], suffixes=("_pandas", "_tensor")
    )
    np.testing.assert_allclose(
        merged["y_pandas"].values,
        merged["y_tensor"].values,
        rtol=1e-5,
        atol=1e-8,
    )

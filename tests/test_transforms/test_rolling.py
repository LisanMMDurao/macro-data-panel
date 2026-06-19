"""Tests for rolling transforms: RollingStd, ZScore, HPFilter."""

import numpy as np
import pandas as pd
import pytest

from market_panel.transforms.rolling import HPFilter, RollingStd, ZScore


def _make_panel(n_series: int = 2, n_periods: int = 100, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_series):
        y = rng.standard_normal(n_periods).cumsum()
        for t in range(n_periods):
            rows.append({
                "unique_id": f"S{i}",
                "ds": pd.Timestamp("2020-01-01") + pd.DateOffset(months=t),
                "y": float(y[t]),
            })
    return pd.DataFrame(rows)


def test_rolling_std_shape():
    df = _make_panel(n_periods=50)
    result = RollingStd(window=10, min_periods=5).apply_pandas(df)
    assert set(result.columns) == {"unique_id", "ds", "y"}
    assert not result["y"].isna().any()


def test_rolling_std_values():
    """Rolling std with window=3 should match pandas rolling."""
    df = _make_panel(n_series=1, n_periods=20)
    result = RollingStd(window=3, min_periods=3).apply_pandas(df)
    expected = df.set_index("ds")["y"].rolling(3, min_periods=3).std().dropna()
    np.testing.assert_allclose(
        result.sort_values("ds")["y"].values,
        expected.values,
        rtol=1e-10,
    )


def test_zscore_mean_zero():
    """Z-score of stationary data over a long-enough window should have approx zero mean."""
    # Use white noise (stationary), not a random walk: cumsum would produce a trending
    # series whose rolling z-scores are systematically off-centre.
    rng = np.random.default_rng(42)
    n = 500
    rows = [
        {"unique_id": "S0", "ds": pd.Timestamp("2020-01-01") + pd.DateOffset(days=t), "y": float(v)}
        for t, v in enumerate(rng.standard_normal(n))
    ]
    df = pd.DataFrame(rows)
    result = ZScore(window=60, min_periods=30).apply_pandas(df)
    assert abs(result["y"].mean()) < 0.3


def test_hpfilter_cycle_plus_trend_equals_original():
    """cycle + trend must equal original series."""
    df = _make_panel(n_series=1, n_periods=40)
    cycle = HPFilter(lam=1600, component="cycle").apply_pandas(df)
    trend = HPFilter(lam=1600, component="trend").apply_pandas(df)

    merged = cycle.merge(trend, on=["unique_id", "ds"], suffixes=("_c", "_t"))
    original = df.copy()
    combined = merged.merge(original.rename(columns={"y": "y_orig"}), on=["unique_id", "ds"])
    np.testing.assert_allclose(
        combined["y_c"] + combined["y_t"],
        combined["y_orig"],
        rtol=1e-6,
        atol=1e-6,
    )


def test_hpfilter_trend_smoother_than_original():
    """HP trend must have lower standard deviation than original."""
    df = _make_panel(n_series=1, n_periods=60)
    trend = HPFilter(lam=1600, component="trend").apply_pandas(df)
    assert trend["y"].std() < df["y"].std()

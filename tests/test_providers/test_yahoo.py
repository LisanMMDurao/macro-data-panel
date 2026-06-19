"""Tests for YahooProvider using mock fixtures."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from market_panel.core.spec import SeriesSpec

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "yahoo_bvsp.json"


def _load_fixture() -> dict:
    with open(FIXTURE_PATH) as f:
        return json.load(f)


@pytest.fixture
def bvsp_spec():
    return SeriesSpec(
        unique_id="IBOVESPA",
        provider="yahoo",
        identifier="^BVSP",
        asset_class="equity_index_br",
        region="BR",
        frequency="B",
        lineage="pipeline",
    )


def _make_mock_history(rows: list) -> pd.DataFrame:
    """Build a fake yfinance history DataFrame."""
    dates = pd.to_datetime([r["ds"] for r in rows])
    closes = [r["y"] for r in rows]
    return pd.DataFrame({"Close": closes}, index=dates)


def test_yahoo_provider_returns_nixtla_schema(bvsp_spec):
    fixture = _load_fixture()
    hist_df = _make_mock_history(fixture["rows"])

    mock_ticker = MagicMock()
    mock_ticker.history.return_value = hist_df

    with patch("market_panel.providers.yahoo._YF_AVAILABLE", True), \
         patch("market_panel.providers.yahoo.yf") as mock_yf:
        mock_yf.Ticker.return_value = mock_ticker

        from market_panel.providers.yahoo import YahooProvider
        df = YahooProvider().fetch(bvsp_spec, start="2023-01-01", end="2023-01-31")

    assert list(df.columns) == ["unique_id", "ds", "y"]
    assert (df["unique_id"] == "IBOVESPA").all()
    assert pd.api.types.is_datetime64_any_dtype(df["ds"])
    assert pd.api.types.is_numeric_dtype(df["y"])
    assert len(df) == len(fixture["rows"])


def test_yahoo_provider_empty_history_returns_empty(bvsp_spec):
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = pd.DataFrame()

    with patch("market_panel.providers.yahoo._YF_AVAILABLE", True), \
         patch("market_panel.providers.yahoo.yf") as mock_yf:
        mock_yf.Ticker.return_value = mock_ticker

        from market_panel.providers.yahoo import YahooProvider
        df = YahooProvider().fetch(bvsp_spec, start="2023-01-01", end="2023-01-31")

    assert df.empty


def test_yahoo_provider_unavailable_returns_empty(bvsp_spec):
    with patch("market_panel.providers.yahoo._YF_AVAILABLE", False):
        from market_panel.providers.yahoo import YahooProvider
        df = YahooProvider().fetch(bvsp_spec, start="2023-01-01", end="2023-01-31")
    assert df.empty

"""Tests for BCBProvider using mock fixtures."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from market_panel.core.spec import SeriesSpec


FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "bcb_sgs_selic.json"


def _load_fixture() -> dict:
    with open(FIXTURE_PATH) as f:
        return json.load(f)


def _fixture_to_df(fixture: dict, series_name: str) -> pd.DataFrame:
    rows = fixture["rows"]
    idx = pd.to_datetime([r["ds"] for r in rows])
    values = [r["y"] for r in rows]
    return pd.DataFrame({series_name: values}, index=idx)


@pytest.fixture
def selic_spec():
    return SeriesSpec(
        unique_id="SELIC_DIARIA",
        provider="bcb_sgs",
        identifier="11",
        asset_class="rate_policy",
        region="BR",
        frequency="B",
        lineage="pipeline",
    )


def test_bcb_provider_returns_nixtla_schema(selic_spec):
    fixture = _load_fixture()
    mock_df = _fixture_to_df(fixture, "SELIC_DIARIA")

    with patch("market_panel.providers.bcb_sgs._BCB_AVAILABLE", True), \
         patch("market_panel.providers.bcb_sgs._sgs") as mock_sgs:
        mock_sgs.get.return_value = mock_df

        from market_panel.providers.bcb_sgs import BCBProvider
        provider = BCBProvider()
        df = provider.fetch(selic_spec, start="2023-01-01", end="2023-01-31")

    assert list(df.columns) == ["unique_id", "ds", "y"]
    assert (df["unique_id"] == "SELIC_DIARIA").all()
    assert pd.api.types.is_datetime64_any_dtype(df["ds"])
    assert pd.api.types.is_numeric_dtype(df["y"])
    assert not df["y"].isna().any()


def test_bcb_provider_empty_response_returns_empty(selic_spec):
    with patch("market_panel.providers.bcb_sgs._BCB_AVAILABLE", True), \
         patch("market_panel.providers.bcb_sgs._sgs") as mock_sgs:
        mock_sgs.get.return_value = pd.DataFrame()

        from market_panel.providers.bcb_sgs import BCBProvider
        provider = BCBProvider()
        df = provider.fetch(selic_spec, start="2023-01-01", end="2023-01-31")

    assert df.empty


def test_bcb_provider_unavailable_returns_empty(selic_spec):
    with patch("market_panel.providers.bcb_sgs._BCB_AVAILABLE", False):
        from market_panel.providers.bcb_sgs import BCBProvider
        provider = BCBProvider()
        df = provider.fetch(selic_spec, start="2023-01-01", end="2023-01-31")

    assert df.empty


def test_bcb_provider_invalid_identifier():
    spec = SeriesSpec(
        unique_id="BAD",
        provider="bcb_sgs",
        identifier="not_a_number",
        asset_class="rate_policy",
        region="BR",
        frequency="B",
        lineage="pipeline",
    )
    with patch("market_panel.providers.bcb_sgs._BCB_AVAILABLE", True):
        from market_panel.providers.bcb_sgs import BCBProvider
        df = BCBProvider().fetch(spec, "2023-01-01", "2023-12-31")
    assert df.empty

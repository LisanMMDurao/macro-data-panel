"""Tests for LocalFileProvider."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from market_panel.core.spec import SeriesSpec
from market_panel.providers.local_file import LocalFileProvider


def _make_nixtla_parquet(tmp_dir: Path, unique_id: str = "TEST") -> Path:
    df = pd.DataFrame({
        "unique_id": unique_id,
        "ds": pd.date_range("2023-01-02", periods=5, freq="B"),
        "y": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    path = tmp_dir / f"{unique_id}.parquet"
    df.to_parquet(path, index=False)
    return path


def _make_wide_csv(tmp_dir: Path) -> Path:
    df = pd.DataFrame({
        "date": pd.date_range("2023-01-02", periods=3, freq="B").strftime("%Y-%m-%d"),
        "SELIC": [13.75, 13.75, 13.75],
    })
    path = tmp_dir / "wide.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def tmp_dir(tmp_path):
    return tmp_path


def test_local_file_reads_nixtla_parquet(tmp_dir):
    path = _make_nixtla_parquet(tmp_dir)
    spec = SeriesSpec(
        unique_id="TEST",
        provider="local_file",
        identifier=str(path),
        asset_class="derived",
        region="BR",
        frequency="B",
        lineage="custom",
    )
    df = LocalFileProvider().fetch(spec, start=None, end=None)
    assert list(df.columns) == ["unique_id", "ds", "y"]
    assert len(df) == 5
    assert not df["y"].isna().any()


def test_local_file_reads_wide_csv(tmp_dir):
    path = _make_wide_csv(tmp_dir)
    spec = SeriesSpec(
        unique_id="SELIC",
        provider="local_file",
        identifier=str(path),
        asset_class="rate_policy",
        region="BR",
        frequency="B",
        lineage="custom",
    )
    df = LocalFileProvider().fetch(spec, start=None, end=None)
    assert list(df.columns) == ["unique_id", "ds", "y"]
    assert len(df) == 3


def test_local_file_missing_returns_empty(tmp_dir):
    spec = SeriesSpec(
        unique_id="MISSING",
        provider="local_file",
        identifier=str(tmp_dir / "nonexistent.parquet"),
        asset_class="derived",
        region="BR",
        frequency="B",
        lineage="custom",
    )
    df = LocalFileProvider().fetch(spec, start=None, end=None)
    assert df.empty
    assert list(df.columns) == ["unique_id", "ds", "y"]


def test_local_file_date_filter(tmp_dir):
    path = _make_nixtla_parquet(tmp_dir)
    spec = SeriesSpec(
        unique_id="TEST",
        provider="local_file",
        identifier=str(path),
        asset_class="derived",
        region="BR",
        frequency="B",
        lineage="custom",
    )
    df = LocalFileProvider().fetch(spec, start="2023-01-03", end="2023-01-04")
    assert len(df) == 2

"""End-to-end test for build_panel using local fixture files."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from market_panel.core.panel import build_panel


def _write_temp_catalog(tmp_path: Path, content: str) -> Path:
    cat = tmp_path / "test_catalog.yaml"
    cat.write_text(content)
    return cat


def _write_custom_parquet(tmp_path: Path, unique_id: str = "MY_DERIVED") -> Path:
    custom_dir = tmp_path / "data" / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        "unique_id": unique_id,
        "ds": pd.date_range("2023-01-02", periods=5, freq="B"),
        "y": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    path = custom_dir / f"{unique_id.lower()}.parquet"
    df.to_parquet(path, index=False)
    return path


def test_build_panel_with_custom_series(tmp_path):
    parquet_path = _write_custom_parquet(tmp_path)

    catalog_content = f"""
series:
  - unique_id:   MY_DERIVED
    provider:    local_file
    identifier:  "{parquet_path}"
    asset_class: derived
    region:      BR
    frequency:   B
    lineage:     custom
    description: "Test custom series"
"""
    cat = _write_temp_catalog(tmp_path, catalog_content)

    panel = build_panel(
        catalog_paths=[str(cat)],
        start="2023-01-01",
        end="2023-12-31",
        data_dir=str(tmp_path / "data"),
    )

    assert not panel.empty
    assert set(panel.columns) == {"unique_id", "ds", "y"}
    assert panel["unique_id"].iloc[0] == "MY_DERIVED"
    assert len(panel) == 5


def test_build_panel_lineage_filter(tmp_path):
    parquet_path = _write_custom_parquet(tmp_path, "CUSTOM_A")

    catalog_content = f"""
series:
  - unique_id:   CUSTOM_A
    provider:    local_file
    identifier:  "{parquet_path}"
    asset_class: derived
    region:      BR
    frequency:   B
    lineage:     custom
    description: "Custom A"
"""
    cat = _write_temp_catalog(tmp_path, catalog_content)

    # With lineage_filter="pipeline" → should return empty (no pipeline series)
    panel = build_panel(
        catalog_paths=[str(cat)],
        start="2023-01-01",
        end="2023-12-31",
        data_dir=str(tmp_path / "data"),
        lineage_filter="pipeline",
    )
    assert panel.empty or panel["unique_id"].nunique() == 0


def test_build_panel_nixtla_schema(tmp_path):
    parquet_path = _write_custom_parquet(tmp_path)
    catalog_content = f"""
series:
  - unique_id:   MY_DERIVED
    provider:    local_file
    identifier:  "{parquet_path}"
    asset_class: derived
    region:      BR
    frequency:   B
    lineage:     custom
"""
    cat = _write_temp_catalog(tmp_path, catalog_content)
    panel = build_panel(catalog_paths=[str(cat)], start="2023-01-01", end="2023-12-31",
                        data_dir=str(tmp_path / "data"))

    from market_panel.utils.validation import assert_nixtla_schema
    assert_nixtla_schema(panel)  # must not raise

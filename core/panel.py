"""build_panel — assemble a Nixtla-format panel from catalogs."""

import logging
from pathlib import Path

import pandas as pd

from .registry import Registry, load_catalogs
from .spec import SeriesSpec

log = logging.getLogger(__name__)

_NIXTLA_COLS = {"unique_id", "ds", "y"}


def _get_provider(name: str):
    from ..providers.bcb_sgs import BCBProvider
    from ..providers.local_file import LocalFileProvider
    from ..providers.yahoo import YahooProvider

    _registry = {
        "bcb_sgs": BCBProvider(),
        "yahoo": YahooProvider(),
        "local_file": LocalFileProvider(),
    }
    if name not in _registry:
        raise ValueError(f"Unknown provider: {name!r}. Available: {list(_registry)}")
    return _registry[name]


def _cache_path(spec: SeriesSpec, start: str, end: str, cache_dir: Path) -> Path:
    safe_id = spec.identifier.replace("/", "_").replace(":", "_").replace("^", "")
    return cache_dir / spec.provider / safe_id / f"{start}_{end}.parquet"


def _apply_transform(df: pd.DataFrame, transform_name: str | None) -> pd.DataFrame:
    if not transform_name:
        return df

    name = transform_name.lower()

    if name == "log_returns":
        from ..transforms.returns import LogReturns
        return LogReturns().apply(df)
    if name == "simple_returns":
        from ..transforms.returns import SimpleReturns
        return SimpleReturns().apply(df)
    if name in ("log_diff", "yoy"):
        from ..transforms.returns import LogDiff
        return LogDiff().apply(df)

    log.warning("Unknown transform %r — skipping", transform_name)
    return df


def build_panel(
    catalog_paths: list[str],
    start: str,
    end: str,
    *,
    data_dir: str | Path = "data",
    no_cache: bool = False,
    lineage_filter: str | None = None,
    device: str | None = None,
) -> pd.DataFrame:
    """Assemble a Nixtla-format panel from one or more YAML catalogs.

    Args:
        catalog_paths: Paths to YAML catalog files.
        start: Start date (ISO 8601, inclusive).
        end: End date (ISO 8601, inclusive).
        data_dir: Root directory for cache/ and custom/ subdirectories.
        no_cache: If True, bypass disk cache and re-fetch all pipeline series.
        lineage_filter: "pipeline", "custom", or None (all series).
        device: Override device for tensor transforms ("cuda", "mps", "cpu", "auto").

    Returns:
        DataFrame with columns [unique_id, ds, y] sorted by (unique_id, ds).
    """
    if device:
        import os
        os.environ["MARKET_PANEL_DEVICE"] = device
        from .device import get_device
        get_device.cache_clear()

    data_dir = Path(data_dir)
    cache_dir = data_dir / "cache"

    specs = load_catalogs(catalog_paths)

    if lineage_filter and lineage_filter != "all":
        specs = [s for s in specs if s.lineage == lineage_filter]
        log.info("Lineage filter %r applied: %d series remaining", lineage_filter, len(specs))

    frames: list[pd.DataFrame] = []

    for spec in specs:
        df = _fetch_spec(spec, start, end, cache_dir, no_cache)
        if df.empty:
            log.warning("Empty result for %s — skipping", spec.unique_id)
            continue
        df = _apply_transform(df, spec.transform)
        if not df.empty:
            frames.append(df)

    if not frames:
        log.warning("No data collected — returning empty panel")
        return pd.DataFrame(columns=["unique_id", "ds", "y"])

    panel = pd.concat(frames, ignore_index=True)
    panel["ds"] = pd.to_datetime(panel["ds"])
    panel = panel.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    from ..utils.validation import assert_nixtla_schema
    assert_nixtla_schema(panel)

    return panel


def _fetch_spec(
    spec: SeriesSpec,
    start: str,
    end: str,
    cache_dir: Path,
    no_cache: bool,
) -> pd.DataFrame:
    if spec.lineage == "custom":
        provider = _get_provider("local_file")
        try:
            return provider.fetch(spec, start=None, end=None)
        except Exception as exc:
            log.warning("Failed to load custom series %s: %s", spec.unique_id, exc)
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

    # pipeline lineage — check cache first
    cache_file = _cache_path(spec, start, end, cache_dir)

    if not no_cache and cache_file.exists():
        try:
            df = pd.read_parquet(cache_file)
            log.debug("Cache hit: %s", spec.unique_id)
            return df
        except Exception as exc:
            log.warning("Cache read failed for %s: %s — re-fetching", spec.unique_id, exc)

    provider = _get_provider(spec.provider)
    try:
        df = provider.fetch(spec, start, end)
    except Exception as exc:
        log.warning("Provider fetch failed for %s: %s", spec.unique_id, exc)
        return pd.DataFrame(columns=["unique_id", "ds", "y"])

    if df.empty:
        return df

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(cache_file, index=False)
        log.debug("Cached: %s → %s", spec.unique_id, cache_file)
    except Exception as exc:
        log.warning("Cache write failed for %s: %s", spec.unique_id, exc)

    return df

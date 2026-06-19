"""BCB/SGS provider — fetches time series from the Brazilian Central Bank API via python-bcb."""

import logging

import pandas as pd

from ..core.provider import DataProvider
from ..core.spec import SeriesSpec

log = logging.getLogger(__name__)

try:
    from bcb import sgs as _sgs
    _BCB_AVAILABLE = True
except ImportError:
    _BCB_AVAILABLE = False
    log.warning(
        "python-bcb not installed — BCBProvider unavailable. "
        "Install with: pip install python-bcb"
    )


class BCBProvider(DataProvider):
    """Fetches macro series from BCB/SGS (Sistema Gerenciador de Séries Temporais).

    spec.identifier must be the numeric SGS series code as a string (e.g. "433" for IPCA).
    Returns long DataFrame [unique_id, ds, y].
    """

    name = "bcb_sgs"

    def fetch(self, spec: SeriesSpec, start: str, end: str) -> pd.DataFrame:
        if not _BCB_AVAILABLE:
            log.error(
                "Cannot fetch %s: python-bcb is not installed. "
                "Run: pip install python-bcb",
                spec.unique_id,
            )
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

        try:
            code = int(spec.identifier)
        except (ValueError, TypeError):
            log.warning(
                "BCBProvider: invalid identifier %r for %s — must be a numeric SGS code",
                spec.identifier, spec.unique_id,
            )
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

        try:
            series = _sgs.get(
                {spec.unique_id: code},
                start=start,
                end=end,
            )
        except Exception as exc:
            log.warning(
                "BCBProvider: failed to fetch %s (code %s): %s",
                spec.unique_id, code, exc,
            )
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

        if series is None or series.empty:
            log.warning("BCBProvider: empty response for %s (code %s)", spec.unique_id, code)
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

        # sgs.get returns a DataFrame with unique_id as column name and DatetimeIndex
        if isinstance(series, pd.DataFrame):
            col = spec.unique_id if spec.unique_id in series.columns else series.columns[0]
            s = series[col]
        else:
            s = series

        s = s.dropna()
        if s.empty:
            log.warning("BCBProvider: all-NaN response for %s", spec.unique_id)
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

        df = pd.DataFrame({
            "unique_id": spec.unique_id,
            "ds": s.index,
            "y": s.values,
        })
        df["ds"] = pd.to_datetime(df["ds"]).dt.tz_localize(None)
        df["y"] = pd.to_numeric(df["y"], errors="coerce")
        df = df.dropna(subset=["y"]).reset_index(drop=True)

        log.debug("BCBProvider: fetched %d rows for %s", len(df), spec.unique_id)
        return df

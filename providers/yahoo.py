"""Yahoo Finance provider — fetches price series via yfinance with parallel downloads."""

import logging

import pandas as pd

from ..core.provider import DataProvider
from ..core.spec import SeriesSpec
from ..utils.dates import strip_timezone
from ..utils.http import parallel_fetch

log = logging.getLogger(__name__)

try:
    import yfinance as yf
    _YF_AVAILABLE = True
except ImportError:
    _YF_AVAILABLE = False
    log.warning(
        "yfinance not installed — YahooProvider unavailable. "
        "Install with: pip install yfinance"
    )

# Yahoo Finance identifiers that trade on weekends (crypto)
_CRYPTO_SUFFIXES = ("-USD", "-BTC", "-ETH")
_CRYPTO_TICKERS = frozenset(["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD",
                              "ADA-USD", "AVAX-USD", "DOT-USD", "LINK-USD", "MATIC-USD",
                              "DOGE-USD", "LTC-USD"])


def _is_crypto(ticker: str) -> bool:
    return ticker in _CRYPTO_TICKERS or any(ticker.endswith(s) for s in _CRYPTO_SUFFIXES)


def _fetch_one(args: tuple) -> pd.DataFrame:
    """Download a single ticker and return [unique_id, ds, y]. Raises on failure."""
    spec, start, end = args
    ticker = spec.identifier
    t = yf.Ticker(ticker)
    hist = t.history(start=start, end=end, auto_adjust=True)

    if hist.empty:
        raise ValueError(f"yfinance returned empty data for {ticker}")

    close = hist["Close"].dropna()
    if close.empty:
        raise ValueError(f"No Close data for {ticker}")

    ds = pd.DatetimeIndex(close.index)
    if ds.tz is not None:
        ds = ds.tz_localize(None)

    df = pd.DataFrame({
        "unique_id": spec.unique_id,
        "ds": ds,
        "y": close.values,
    })

    if not _is_crypto(ticker):
        df = df[pd.to_datetime(df["ds"]).dt.dayofweek < 5]

    return df.reset_index(drop=True)


class YahooProvider(DataProvider):
    """Fetches OHLCV price series from Yahoo Finance.

    spec.identifier is the Yahoo Finance ticker (e.g. "^BVSP", "BRL=X", "AAPL").
    Returns daily Close prices in long format [unique_id, ds, y].

    For batch operations across multiple specs, use fetch_many() to leverage
    parallel downloading.
    """

    name = "yahoo"

    def fetch(self, spec: SeriesSpec, start: str, end: str) -> pd.DataFrame:
        if not _YF_AVAILABLE:
            log.error(
                "Cannot fetch %s: yfinance is not installed. Run: pip install yfinance",
                spec.unique_id,
            )
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

        try:
            df = _fetch_one((spec, start, end))
            log.debug("YahooProvider: fetched %d rows for %s", len(df), spec.unique_id)
            return df
        except Exception as exc:
            log.warning("YahooProvider: failed to fetch %s (%s): %s", spec.unique_id, spec.identifier, exc)
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

    def fetch_many(
        self,
        specs: list[SeriesSpec],
        start: str,
        end: str,
        max_workers: int = 10,
    ) -> list[pd.DataFrame]:
        """Fetch multiple series in parallel.

        Returns a list of DataFrames (empty DataFrames for failed fetches).
        """
        if not _YF_AVAILABLE:
            log.error("yfinance not installed — fetch_many unavailable")
            return [pd.DataFrame(columns=["unique_id", "ds", "y"])] * len(specs)

        args = [(spec, start, end) for spec in specs]

        def _fallback(arg, exc):
            spec = arg[0]
            log.warning("YahooProvider: failed %s (%s): %s", spec.unique_id, spec.identifier, exc)
            return pd.DataFrame(columns=["unique_id", "ds", "y"])

        results = parallel_fetch(_fetch_one, args, max_workers=max_workers, fallback=_fallback)
        return results

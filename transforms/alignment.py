"""Panel alignment transforms: NaNImputer, AlignBusinessDays, AntiLookAhead."""

import pandas as pd

from .base import Transform


class NaNImputer(Transform):
    """Impute missing values per unique_id using configurable methods.

    Methods (match transformadados.py MetodoImputacao):
      "ffill"        — forward-fill, then backward-fill for leading NaN
      "bfill"        — backward-fill, then forward-fill
      "mean"         — replace with column mean
      "median"       — replace with column median
      "interpolate"  — linear interpolation, then ffill/bfill edges
      "zero"         — fill with 0
    """

    def __init__(self, method: str = "ffill", **kw):
        super().__init__(**kw)
        if method not in ("ffill", "bfill", "mean", "median", "interpolate", "zero"):
            raise ValueError(f"Unknown NaN imputation method: {method!r}")
        self.method = method

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        def _impute(s: pd.Series) -> pd.Series:
            if self.method == "ffill":
                return s.ffill().bfill()
            if self.method == "bfill":
                return s.bfill().ffill()
            if self.method == "mean":
                return s.fillna(s.mean())
            if self.method == "median":
                return s.fillna(s.median())
            if self.method == "interpolate":
                return s.interpolate(method="linear").ffill().bfill()
            if self.method == "zero":
                return s.fillna(0)
            return s

        df["y"] = df.groupby("unique_id")["y"].transform(_impute)
        return df


class AlignBusinessDays(Transform):
    """Resample all series to a common business-day calendar.

    Missing values are forward-filled up to max_gap_days; remaining NaN dropped.
    """

    def __init__(self, freq: str = "B", max_gap_days: int = 5, **kw):
        super().__init__(**kw)
        self.freq = freq
        self.max_gap_days = max_gap_days

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["ds"] = pd.to_datetime(df["ds"])
        frames = []
        for uid, group in df.groupby("unique_id"):
            group = group.set_index("ds").sort_index()
            resampled = group["y"].resample(self.freq).last()
            resampled = resampled.ffill(limit=self.max_gap_days).dropna()
            resampled = resampled.reset_index()
            resampled.columns = ["ds", "y"]
            resampled["unique_id"] = uid
            frames.append(resampled[["unique_id", "ds", "y"]])
        if not frames:
            return pd.DataFrame(columns=["unique_id", "ds", "y"])
        return pd.concat(frames, ignore_index=True)


class AntiLookAhead(Transform):
    """Shift series by their publication_latency to prevent look-ahead bias.

    Reads latency from metadata in the SeriesSpec; if not available, no shift is applied.
    Latency map (business days):
      tempo_real   → 0
      muito_baixa  → 1
      baixa        → 3
      media        → 10
      alta         → 21
      muito_alta   → 63
    """

    _LATENCY_DAYS = {
        "tempo_real": 0,
        "muito_baixa": 1,
        "baixa": 3,
        "media": 10,
        "alta": 21,
        "muito_alta": 63,
    }

    def __init__(self, latency_map: dict[str, int] | None = None, **kw):
        super().__init__(**kw)
        self.latency_map = latency_map or self._LATENCY_DAYS

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        if "publication_latency" not in df.columns:
            return df

        df = df.copy()
        frames = []
        for uid, group in df.groupby("unique_id"):
            latency_val = group["publication_latency"].iloc[0]
            shift = self.latency_map.get(str(latency_val).lower(), 0)
            if shift > 0:
                group = group.copy()
                group["ds"] = group["ds"] + pd.tseries.offsets.BusinessDay(shift)
            frames.append(group)

        return pd.concat(frames, ignore_index=True)

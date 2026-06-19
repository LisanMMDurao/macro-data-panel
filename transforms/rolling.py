"""Rolling and statistical transforms: RollingMean, RollingStd, ZScore, Standardize,
PairwiseCorrelation, HPFilter, AnnualizedVol.

All operate on Nixtla long format [unique_id, ds, y].
"""

import logging

import numpy as np
import pandas as pd

from .base import Transform

log = logging.getLogger(__name__)


def _rolling_per_series(df: pd.DataFrame, fn) -> pd.DataFrame:
    out = df.copy()
    out["y"] = out.groupby("unique_id")["y"].transform(fn)
    return out.dropna(subset=["y"]).reset_index(drop=True)


class RollingMean(Transform):
    def __init__(self, window: int = 21, min_periods: int | None = None, **kw):
        super().__init__(**kw)
        self.window = window
        self.min_periods = min_periods or window // 2

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        return _rolling_per_series(
            df, lambda s: s.rolling(self.window, min_periods=self.min_periods).mean()
        )


class RollingStd(Transform):
    """Rolling standard deviation (annualizable via periods_per_year)."""

    def __init__(self, window: int = 21, min_periods: int | None = None, annualize: bool = False, periods_per_year: int = 252, **kw):
        super().__init__(**kw)
        self.window = window
        self.min_periods = min_periods or window // 2
        self.annualize = annualize
        self.periods_per_year = periods_per_year

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        factor = self.periods_per_year ** 0.5 if self.annualize else 1.0
        return _rolling_per_series(
            df, lambda s: s.rolling(self.window, min_periods=self.min_periods).std() * factor
        )

    def apply_tensor(self, df: pd.DataFrame) -> pd.DataFrame:
        import torch
        from ..core.device import to_tensor

        factor = self.periods_per_year ** 0.5 if self.annualize else 1.0
        result_frames = []
        for uid, group in df.groupby("unique_id"):
            y = to_tensor(group["y"].values)
            T = len(y)
            stds = torch.full((T,), float("nan"), device=y.device, dtype=y.dtype)
            for t in range(self.window - 1, T):
                window_data = y[max(0, t - self.window + 1): t + 1]
                if len(window_data) >= self.min_periods:
                    stds[t] = window_data.std() * factor
            frame = group.copy()
            frame["y"] = stds.cpu().numpy()
            result_frames.append(frame)

        out = pd.concat(result_frames, ignore_index=True)
        return out.dropna(subset=["y"]).reset_index(drop=True)


class AnnualizedVol(RollingStd):
    """Shorthand for annualized rolling volatility (252-day convention)."""

    def __init__(self, window: int = 21, **kw):
        super().__init__(window=window, annualize=True, periods_per_year=252, **kw)


class ZScore(Transform):
    """Rolling Z-score: (y - rolling_mean) / rolling_std per unique_id."""

    def __init__(self, window: int = 252, min_periods: int | None = None, **kw):
        super().__init__(**kw)
        self.window = window
        self.min_periods = min_periods or window // 2

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        def _zscore(s):
            roll = s.rolling(self.window, min_periods=self.min_periods)
            return (s - roll.mean()) / roll.std()
        return _rolling_per_series(df, _zscore)


class Standardize(Transform):
    """Global Z-score (mean and std over the entire history) per unique_id."""

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        def _std(s):
            mu, sigma = s.mean(), s.std()
            if sigma == 0:
                return s - mu
            return (s - mu) / sigma
        return _rolling_per_series(df, _std)


class PairwiseCorrelation(Transform):
    """Rolling pairwise correlation matrix across all unique_ids.

    Input: Nixtla long format. Output: long format where unique_id is "CORR_{A}_{B}".
    WARNING: O(N² × T) — large panels will be slow on CPU.
    """

    def __init__(self, window: int = 63, min_periods: int | None = None, **kw):
        super().__init__(**kw)
        self.window = window
        self.min_periods = min_periods or window // 2

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        wide = df.pivot(index="ds", columns="unique_id", values="y")
        rolling_corr = wide.rolling(self.window, min_periods=self.min_periods).corr()
        # rolling_corr has MultiIndex (ds, unique_id_a) with columns unique_id_b
        frames = []
        for (ds, uid_a), row in rolling_corr.iterrows():
            for uid_b, val in row.items():
                if uid_a < uid_b and not np.isnan(val):  # upper triangle only
                    frames.append({
                        "unique_id": f"CORR_{uid_a}_{uid_b}",
                        "ds": ds,
                        "y": val,
                    })
        if not frames:
            return pd.DataFrame(columns=["unique_id", "ds", "y"])
        return pd.DataFrame(frames)

    def apply_tensor(self, df: pd.DataFrame) -> pd.DataFrame:
        import torch
        from ..core.device import to_tensor

        wide = df.pivot(index="ds", columns="unique_id", values="y").dropna()
        cols = list(wide.columns)
        Y = to_tensor(wide.values)  # (T, N)
        T, N = Y.shape
        frames = []

        for t in range(self.window - 1, T):
            block = Y[max(0, t - self.window + 1): t + 1]  # (W, N)
            if block.shape[0] < (self.min_periods or self.window // 2):
                continue
            mu = block.mean(dim=0, keepdim=True)
            centered = block - mu
            cov = (centered.T @ centered) / (block.shape[0] - 1)
            std = torch.sqrt(torch.diag(cov))
            outer_std = std.unsqueeze(1) * std.unsqueeze(0)
            corr = cov / outer_std.clamp(min=1e-8)
            ds = wide.index[t]
            for i in range(N):
                for j in range(i + 1, N):
                    frames.append({
                        "unique_id": f"CORR_{cols[i]}_{cols[j]}",
                        "ds": ds,
                        "y": corr[i, j].item(),
                    })

        if not frames:
            return pd.DataFrame(columns=["unique_id", "ds", "y"])
        return pd.DataFrame(frames)


class HPFilter(Transform):
    """Hodrick-Prescott filter — returns cycle component per unique_id.

    Solves: (I + λ·D'D)⁻¹ y  where D is the second-difference matrix.
    Supports batch solve on GPU via torch.linalg.solve.
    """

    def __init__(self, lam: float = 1600.0, component: str = "cycle", **kw):
        super().__init__(**kw)
        self.lam = lam
        self.component = component  # "cycle" | "trend"

    def _hp(self, y: np.ndarray) -> np.ndarray:
        T = len(y)
        if T < 4:
            return np.zeros(T)
        # Build second-difference matrix D2 (T-2 × T)
        D = np.zeros((T - 2, T))
        for i in range(T - 2):
            D[i, i] = 1
            D[i, i + 1] = -2
            D[i, i + 2] = 1
        A = np.eye(T) + self.lam * D.T @ D
        trend = np.linalg.solve(A, y)
        return y - trend if self.component == "cycle" else trend

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        result_frames = []
        for uid, group in df.groupby("unique_id"):
            y = group["y"].values.astype(float)
            filtered = self._hp(y)
            frame = group.copy()
            frame["y"] = filtered
            result_frames.append(frame)
        if not result_frames:
            return df.iloc[0:0].copy()
        return pd.concat(result_frames, ignore_index=True)

    def apply_tensor(self, df: pd.DataFrame) -> pd.DataFrame:
        """Batch HP filter via torch.linalg.solve — all series at once."""
        import torch
        from ..core.device import to_tensor

        groups = [group for _, group in df.groupby("unique_id")]
        # All series must have same length for batching; otherwise fall back
        lengths = {len(g) for g in groups}
        if len(lengths) > 1:
            log.debug("HPFilter.apply_tensor: unequal series lengths — falling back to pandas path")
            return self.apply_pandas(df)

        T = lengths.pop()
        if T < 4:
            return self.apply_pandas(df)

        # Build D2
        D = np.zeros((T - 2, T))
        for i in range(T - 2):
            D[i, i] = 1; D[i, i + 1] = -2; D[i, i + 2] = 1
        A_np = np.eye(T) + self.lam * D.T @ D
        A = to_tensor(A_np)  # (T, T)

        # Y: (N, T)
        Y = torch.stack([to_tensor(g["y"].values) for g in groups])  # (N, T)

        # Solve A × trend.T = Y.T  → (T, N)
        # torch.linalg.solve(A, B): A (T,T), B (T,N) → X (T,N) where A@X = B
        try:
            trend_T = torch.linalg.solve(A, Y.T)  # (T, N)
            trend = trend_T.T  # (N, T)
        except Exception as exc:
            log.warning("HPFilter tensor solve failed (%s) — falling back to pandas", exc)
            return self.apply_pandas(df)

        result_frames = []
        for k, (group, g_trend) in enumerate(zip(groups, trend)):
            frame = group.copy()
            t_np = g_trend.cpu().numpy()
            frame["y"] = (group["y"].values - t_np) if self.component == "cycle" else t_np
            result_frames.append(frame)

        return pd.concat(result_frames, ignore_index=True)

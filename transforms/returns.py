"""Return transforms: LogReturns, SimpleReturns, LogDiff.

All operate on Nixtla long format [unique_id, ds, y] and drop the first NaN row
per series produced by the diff/shift operation.
"""

import numpy as np
import pandas as pd

from .base import Transform, TENSOR_THRESHOLD


def _apply_per_series(df: pd.DataFrame, fn) -> pd.DataFrame:
    """Apply fn(group['y']) per unique_id group, return long format."""
    out = df.copy()
    out["y"] = out.groupby("unique_id")["y"].transform(fn)
    return out.dropna(subset=["y"]).reset_index(drop=True)


class LogReturns(Transform):
    """Compute log returns: ln(y_t / y_{t-1}) per unique_id."""

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        return _apply_per_series(df, lambda s: np.log(s / s.shift(1)))

    def apply_tensor(self, df: pd.DataFrame) -> pd.DataFrame:
        import torch
        from ..core.device import to_tensor

        result_frames = []
        for uid, group in df.groupby("unique_id"):
            y = to_tensor(group["y"].values)
            log_ret = torch.log(y[1:] / y[:-1])
            frame = group.iloc[1:].copy()
            frame["y"] = log_ret.cpu().numpy()
            result_frames.append(frame)

        if not result_frames:
            return df.iloc[0:0].copy()
        return pd.concat(result_frames, ignore_index=True)


class SimpleReturns(Transform):
    """Compute simple returns: (y_t - y_{t-1}) / y_{t-1} per unique_id."""

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        return _apply_per_series(df, lambda s: s.pct_change())

    def apply_tensor(self, df: pd.DataFrame) -> pd.DataFrame:
        import torch
        from ..core.device import to_tensor

        result_frames = []
        for uid, group in df.groupby("unique_id"):
            y = to_tensor(group["y"].values)
            ret = (y[1:] - y[:-1]) / y[:-1]
            frame = group.iloc[1:].copy()
            frame["y"] = ret.cpu().numpy()
            result_frames.append(frame)

        if not result_frames:
            return df.iloc[0:0].copy()
        return pd.concat(result_frames, ignore_index=True)


class LogDiff(Transform):
    """Compute log first difference: ln(y_t) - ln(y_{t-1}) per unique_id.

    Equivalent to log returns but avoids division; handles near-zero values better.
    """

    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        return _apply_per_series(df, lambda s: np.log(s).diff())

    def apply_tensor(self, df: pd.DataFrame) -> pd.DataFrame:
        import torch
        from ..core.device import to_tensor

        result_frames = []
        for uid, group in df.groupby("unique_id"):
            y = to_tensor(group["y"].values)
            log_diff = torch.log(y[1:]) - torch.log(y[:-1])
            frame = group.iloc[1:].copy()
            frame["y"] = log_diff.cpu().numpy()
            result_frames.append(frame)

        if not result_frames:
            return df.iloc[0:0].copy()
        return pd.concat(result_frames, ignore_index=True)

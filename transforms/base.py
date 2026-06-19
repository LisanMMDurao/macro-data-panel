"""Transform ABC with device-aware routing."""

from abc import ABC, abstractmethod

import pandas as pd

TENSOR_THRESHOLD = 50 * 252  # ~50 series × 1 year of daily data


class Transform(ABC):
    """Base class for all data transforms.

    apply() auto-routes to apply_tensor() when:
    - device is not CPU
    - panel size exceeds TENSOR_THRESHOLD
    - force_cpu is False

    Subclasses must implement apply_pandas(). apply_tensor() is optional.
    """

    def __init__(self, force_cpu: bool = False):
        self.force_cpu = force_cpu

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        use_tensor = False
        if not self.force_cpu and len(df) > TENSOR_THRESHOLD:
            try:
                from ..core.device import get_device
                device = get_device()
                use_tensor = device is not None and device.type != "cpu"
            except Exception:
                pass

        if use_tensor:
            try:
                return self.apply_tensor(df)
            except Exception:
                pass  # silent fallback to pandas path

        return self.apply_pandas(df)

    @abstractmethod
    def apply_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        """CPU implementation using pandas. Always available."""

    def apply_tensor(self, df: pd.DataFrame) -> pd.DataFrame:
        """Accelerated implementation. Override in subclasses that support it."""
        return self.apply_pandas(df)

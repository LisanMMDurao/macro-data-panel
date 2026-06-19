from abc import ABC, abstractmethod
from typing import ClassVar

import pandas as pd

from .spec import SeriesSpec


class DataProvider(ABC):
    """Base class for all data providers.

    Contract:
    - fetch() always returns DataFrame with columns [unique_id, ds, y]
    - On failure: returns empty DataFrame and logs WARNING — never raises
    - Never imports or uses torch; never accesses GPU
    """

    name: ClassVar[str]

    @abstractmethod
    def fetch(self, spec: SeriesSpec, start: str, end: str) -> pd.DataFrame:
        """Fetch series data and return in Nixtla format [unique_id, ds, y]."""

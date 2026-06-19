"""market_panel — unified macroeconomic and financial data panel framework."""

from .core.panel import build_panel
from .core.spec import SeriesSpec
from .core.enums import AssetClass, DataLineage, Frequency, Region
from .core.device import get_device, device_info

__all__ = [
    "build_panel",
    "SeriesSpec",
    "AssetClass",
    "DataLineage",
    "Frequency",
    "Region",
    "get_device",
    "device_info",
]

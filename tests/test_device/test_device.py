"""Tests for device detection utilities."""

import os
from unittest.mock import patch

import pytest


def _clear_cache():
    try:
        from market_panel.core.device import get_device
        get_device.cache_clear()
    except Exception:
        pass


def test_get_device_cpu_env_var():
    _clear_cache()
    with patch.dict(os.environ, {"MARKET_PANEL_DEVICE": "cpu"}):
        from market_panel.core.device import get_device
        get_device.cache_clear()
        try:
            import torch
            d = get_device()
            assert d.type == "cpu"
        except ImportError:
            pytest.skip("torch not installed")
    _clear_cache()


def test_get_device_returns_something():
    _clear_cache()
    from market_panel.core.device import get_device
    get_device.cache_clear()
    result = get_device()
    # Either None (torch not installed) or a valid device
    if result is not None:
        assert result.type in ("cpu", "cuda", "mps")
    _clear_cache()


def test_device_info_returns_dict():
    from market_panel.core.device import device_info
    info = device_info()
    assert isinstance(info, dict)
    assert "device" in info
    assert "type" in info


def test_to_tensor_requires_torch():
    pytest.importorskip("torch")
    import numpy as np
    from market_panel.core.device import to_tensor, get_device
    get_device.cache_clear()
    with patch.dict(os.environ, {"MARKET_PANEL_DEVICE": "cpu"}):
        get_device.cache_clear()
        arr = np.array([1.0, 2.0, 3.0])
        t = to_tensor(arr)
        assert list(t.numpy()) == pytest.approx([1.0, 2.0, 3.0])
    _clear_cache()

import logging
import os
from functools import lru_cache

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_device(prefer: str | None = None):
    """Return the best available torch.device.

    Priority: MARKET_PANEL_DEVICE env var > prefer arg > auto (CUDA > MPS > CPU).
    Result is cached — call get_device.cache_clear() to re-detect after hardware changes.
    """
    import torch

    env = os.environ.get("MARKET_PANEL_DEVICE", "").lower().strip()
    requested = env or (prefer.lower() if prefer else None)

    if requested == "cpu":
        return torch.device("cpu")

    if requested == "cuda":
        if not torch.cuda.is_available():
            log.warning("CUDA requested but unavailable — falling back to CPU")
            return torch.device("cpu")
        return torch.device("cuda")

    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            log.warning("MPS requested but unavailable — falling back to CPU")
            return torch.device("cpu")
        return torch.device("mps")

    # Auto-detect
    if requested and requested not in ("cuda", "mps", "cpu", "auto"):
        log.warning("Unknown device %r — falling back to auto-detect", requested)

    try:
        import torch as _torch
        if _torch.cuda.is_available():
            return _torch.device("cuda")
        if hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available():
            return _torch.device("mps")
    except Exception:
        pass

    try:
        import torch as _torch
        return _torch.device("cpu")
    except ImportError:
        # torch not installed — transforms fall back to pandas-only path
        return None


def device_info() -> dict:
    """Return human-readable device information dict."""
    d = get_device()
    if d is None:
        return {"device": "cpu (torch not installed)", "type": "cpu"}

    info: dict = {"device": str(d), "type": d.type}

    try:
        import torch
        if d.type == "cuda":
            info["name"] = torch.cuda.get_device_name(0)
            info["capability"] = torch.cuda.get_device_capability(0)
            info["mem_total_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 2
            )
        elif d.type == "mps":
            info["name"] = "Apple Silicon GPU (MPS backend)"
    except Exception:
        pass

    return info


def to_tensor(arr, dtype=None):
    """Convert numpy array or pandas Series/DataFrame to a tensor on the active device.

    Forces float32 for MPS compatibility (MPS does not support float64 in many ops).
    """
    import numpy as np
    import torch

    if dtype is None:
        d = get_device()
        dtype = torch.float32 if (d is not None and d.type == "mps") else torch.float64

    if hasattr(arr, "values"):
        arr = arr.values
    return torch.as_tensor(np.asarray(arr, dtype=np.float64), dtype=dtype, device=get_device())

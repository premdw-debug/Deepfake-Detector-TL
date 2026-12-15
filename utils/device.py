"""Device selection: CUDA -> MPS (Apple Silicon) -> CPU, with a real smoke test for MPS."""
from __future__ import annotations

import os

import config.settings  # noqa: F401  (sets PYTORCH_ENABLE_MPS_FALLBACK before torch import)
import torch

from utils.logging_config import get_logger

log = get_logger(__name__)


def _mps_works() -> bool:
    """is_available() can be True while real allocations still fail, so we actually try one."""
    try:
        x = torch.ones(2, device="mps") * 2
        return bool(x.cpu().sum().item() == 4.0)
    except Exception as exc:  # noqa: BLE001 - any failure means "do not use MPS"
        log.warning("MPS reported available but a test tensor failed: %s", exc)
        return False


def select_device(override: str | None = None) -> torch.device:
    """Pick the best device. `override` or env DEEPGUARD_DEVICE forces one (cuda | mps | cpu)."""
    forced = (override or os.getenv("DEEPGUARD_DEVICE", "")).strip().lower()
    if forced:
        if forced == "cuda" and not torch.cuda.is_available():
            log.warning("Requested cuda but it is unavailable; falling back to cpu")
            return torch.device("cpu")
        if forced == "mps" and not (torch.backends.mps.is_built() and torch.backends.mps.is_available() and _mps_works()):
            log.warning("Requested mps but it is unavailable; falling back to cpu")
            return torch.device("cpu")
        return torch.device(forced)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_built() and torch.backends.mps.is_available() and _mps_works():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    if device.type == "mps":
        return "Apple Silicon GPU (MPS)"
    return "CPU"

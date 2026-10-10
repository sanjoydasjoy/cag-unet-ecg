"""Device-matched front-end filtering (WORK_PLAN 1.4).

Matches the external cohort's acquisition settings (EDAN SE-12: 0.67-75 Hz,
50 Hz notch) so PTB-XL training data, synthetic corruption, real-noise test
records and baselines all pass through the same band.

Zero-phase (forward-backward) filtering is used so fiducial timing is not shifted.
Apply it to BOTH the clean target and the corrupted input *after* Stage 2, so that
input - target equals the filtered artifact exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class DeviceFilterConfig:
    enabled: bool = True
    highpass_hz: float = 0.67
    lowpass_hz: float = 75.0
    order: int = 4
    notch_hz: float | None = 50.0
    notch_q: float = 30.0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "DeviceFilterConfig":
        if not cfg:
            return cls()
        notch = cfg.get("notch_hz", 50.0)
        return cls(
            enabled=bool(cfg.get("enabled", True)),
            highpass_hz=float(cfg.get("highpass_hz", 0.67)),
            lowpass_hz=float(cfg.get("lowpass_hz", 75.0)),
            order=int(cfg.get("order", 4)),
            notch_hz=None if notch is None else float(notch),
            notch_q=float(cfg.get("notch_q", 30.0)),
        )


@lru_cache(maxsize=16)
def _design(fs_hz: float, cfg: DeviceFilterConfig) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    nyq = 0.5 * fs_hz
    if not (0.0 < cfg.highpass_hz < cfg.lowpass_hz < nyq):
        raise ValueError(f"Invalid band {cfg.highpass_hz}-{cfg.lowpass_hz} Hz for fs={fs_hz}")
    sos = signal.butter(cfg.order, [cfg.highpass_hz, cfg.lowpass_hz], btype="bandpass", fs=fs_hz, output="sos")
    notch = None
    if cfg.notch_hz is not None:
        if not (0.0 < cfg.notch_hz < nyq):
            raise ValueError(f"Invalid notch {cfg.notch_hz} Hz for fs={fs_hz}")
        notch = signal.iirnotch(cfg.notch_hz, cfg.notch_q, fs=fs_hz)
    return sos, notch


def apply_device_filter(ecg: np.ndarray, fs_hz: float, cfg: DeviceFilterConfig) -> np.ndarray:
    """Filter a (T, C) or (T,) array along time. Returns float32; input is not modified."""
    x = np.asarray(ecg, dtype=np.float64)
    if not cfg.enabled:
        return x.astype(np.float32)
    if x.ndim not in (1, 2):
        raise ValueError(f"apply_device_filter expects (T,) or (T, C); got {x.shape}")
    sos, notch = _design(float(fs_hz), cfg)
    y = signal.sosfiltfilt(sos, x, axis=0)
    if notch is not None:
        b, a = notch
        y = signal.filtfilt(b, a, y, axis=0)
    if not np.all(np.isfinite(y)):
        raise ValueError("Device filter produced non-finite values")
    return y.astype(np.float32)

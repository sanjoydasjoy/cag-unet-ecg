"""Severity matching across noise arms (WORK_PLAN 3.7) and ground-truth severity maps (3.4).

Matching: the additive arm's *total* corruption SNR distribution (10 log10 P_clean / P_(corrupted-clean) over all
leads, structural dropout included) is measured once on clean_train and stored as a quantile table. The
dipole and electrode arms draw their additive-artifact SNR from that table, so arms differ in structure, not
strength. Lead-off and reversal are structural failures on top of the additive part.

Ground truth: severity(t) = 1 - exp(-movingRMS(artifact)(t) / ref), in [0, 1), where ref is the median per-lead RMS
of the clean ECG (floored). It is computed from the exact artifact the simulator added.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter1d

PROJECT_ROOT = Path(__file__).resolve().parents[3]
N_QUANTILES = 101
# Severity ground-truth definition shared by the simulator and the runtime (arm-agnostic lead-level targets).
SEVERITY_WINDOW_S = 1.0
SEVERITY_REF_FLOOR_MV = 0.02


@lru_cache(maxsize=8)
def _load_quantiles(path_str: str) -> np.ndarray:
    data = json.loads(Path(path_str).read_text(encoding="utf-8"))
    q = np.asarray(data["snr_db_quantiles"], dtype=np.float64)
    if q.shape != (N_QUANTILES,) or not np.all(np.isfinite(q)) or np.any(np.diff(q) < 0):
        raise ValueError(f"Invalid SNR quantile table in {path_str}")
    return q


def resolve_calibration_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def draw_snr_db(rng: np.random.Generator, cfg: dict[str, Any]) -> float:
    """Total additive-artifact SNR (dB): from the calibration table, or an explicit uniform range."""
    rng_cfg = cfg.get("snr_db_range")
    calib = cfg.get("snr_calibration")
    if (rng_cfg is None) == (calib is None):
        raise ValueError("Set exactly one of 'snr_calibration' (path) or 'snr_db_range' ([lo, hi]) in the arm config.")
    if rng_cfg is not None:
        lo, hi = float(rng_cfg[0]), float(rng_cfg[1])
        return float(rng.uniform(min(lo, hi), max(lo, hi)))
    path = resolve_calibration_path(calib)
    if not path.exists():
        raise FileNotFoundError(f"Severity calibration file not found: {path}. Run scripts/setup/calibrate_severity.py.")
    q = _load_quantiles(str(path))
    return float(np.interp(rng.random(), np.linspace(0.0, 1.0, N_QUANTILES), q))


def moving_rms(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving RMS along time for (T, C)."""
    return np.sqrt(np.maximum(uniform_filter1d(np.asarray(x, np.float64) ** 2, size=max(1, int(window)), axis=0, mode="nearest"), 0.0))


def reference_amplitude(clean: np.ndarray, floor_mv: float) -> float:
    rms = np.sqrt(np.mean(np.asarray(clean, np.float64) ** 2, axis=0))
    return float(max(np.median(rms), floor_mv))


def severity_map(artifact: np.ndarray, ref: float, window: int) -> np.ndarray:
    return (1.0 - np.exp(-moving_rms(artifact, window) / ref)).astype(np.float32)


def total_snr_db(clean: np.ndarray, corrupted: np.ndarray, eps: float = 1e-12) -> float:
    c = np.asarray(clean, np.float64)
    d = np.asarray(corrupted, np.float64) - c
    return float(10.0 * np.log10((np.mean(c**2) + eps) / (np.mean(d**2) + eps)))

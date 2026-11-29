from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .snr import compute_snr_db


def welch_psd(
    x: np.ndarray,
    fs_hz: float,
    nperseg: int = 2048,
    noverlap: int | None = None,
    window: Literal["hann"] = "hann",
) -> tuple[np.ndarray, np.ndarray]:
    """Simple Welch PSD (numpy-only) for validation/diagnostics.

    Returns (freqs, psd) with one-sided spectrum.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        x = x.reshape(-1)

    fs = float(fs_hz)
    n = int(x.shape[0])
    nperseg = int(min(max(16, nperseg), n))
    noverlap = int(nperseg // 2 if noverlap is None else noverlap)
    if noverlap >= nperseg:
        raise ValueError("noverlap must be < nperseg")

    step = nperseg - noverlap
    if step <= 0:
        raise ValueError("Invalid nperseg/noverlap")

    if window == "hann":
        w = np.hanning(nperseg)
    else:
        raise ValueError(f"Unsupported window: {window}")

    scale = 1.0 / (fs * (w**2).sum())

    n_windows = 1 + (n - nperseg) // step if n >= nperseg else 1
    psd_accum = None

    for i in range(n_windows):
        start = i * step
        seg = x[start : start + nperseg]
        if seg.shape[0] < nperseg:
            seg = np.pad(seg, (0, nperseg - seg.shape[0]))
        seg = seg - seg.mean()
        segw = seg * w
        fft = np.fft.rfft(segw)
        pxx = (np.abs(fft) ** 2) * scale
        if psd_accum is None:
            psd_accum = pxx
        else:
            psd_accum = psd_accum + pxx

    psd = psd_accum / float(n_windows)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    return freqs.astype(np.float64), psd.astype(np.float64)


def band_power(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float) -> float:
    freqs = np.asarray(freqs)
    psd = np.asarray(psd)
    mask = (freqs >= float(f_lo)) & (freqs <= float(f_hi))
    if not np.any(mask):
        return 0.0
    # Integrate with simple Riemann sum.
    df = float(np.mean(np.diff(freqs))) if freqs.size > 1 else 1.0
    return float(np.sum(psd[mask]) * df)


def band_power_fraction(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float) -> float:
    total = band_power(freqs, psd, freqs.min(), freqs.max())
    if total <= 0:
        return 0.0
    return band_power(freqs, psd, f_lo, f_hi) / total


@dataclass(frozen=True)
class PSDValidationResult:
    kind: str
    fs_hz: float
    low_band_fraction: float
    mid_band_fraction: float
    high_band_fraction: float
    emg_band_fraction: float
    bw_band_fraction: float


def validate_noise_psd(noise: np.ndarray, fs_hz: float, kind: Literal["bw", "ma", "em"]) -> PSDValidationResult:
    """Basic spectral sanity checks (heuristic, for research diagnostics)."""
    noise = np.asarray(noise)
    if noise.ndim != 1:
        noise = noise.reshape(-1)

    f, p = welch_psd(noise, fs_hz)

    # Literature-consistent heuristics:
    # - BW should be dominated by <0.5 Hz
    # - MA/EMG should have significant energy in 20–500 Hz
    # - EM (electrode motion) often concentrates more in low-mid bands; treat it separately.
    low = band_power_fraction(f, p, 0.0, 0.5)
    mid = band_power_fraction(f, p, 0.5, 20.0)
    high = band_power_fraction(f, p, 20.0, min(500.0, float(fs_hz) / 2.0))
    emg_band = band_power_fraction(f, p, 20.0, min(150.0, float(fs_hz) / 2.0))
    bw_band = band_power_fraction(f, p, 0.0, 0.5)

    return PSDValidationResult(
        kind=kind,
        fs_hz=float(fs_hz),
        low_band_fraction=low,
        mid_band_fraction=mid,
        high_band_fraction=high,
        emg_band_fraction=emg_band,
        bw_band_fraction=bw_band,
    )


def verify_snr(clean: np.ndarray, corrupted: np.ndarray) -> float:
    """Estimate achieved SNR in dB from clean and corrupted signal.

    Assumes corrupted = clean + noise_total.
    """
    clean = np.asarray(clean, dtype=np.float64)
    corrupted = np.asarray(corrupted, dtype=np.float64)
    noise = corrupted - clean
    return compute_snr_db(clean, noise)

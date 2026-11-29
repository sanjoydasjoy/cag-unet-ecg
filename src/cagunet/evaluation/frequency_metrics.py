from __future__ import annotations

import math

import numpy as np
import torch

try:
    from scipy.signal import welch
except Exception:  # pragma: no cover - optional dependency
    welch = None  # type: ignore[assignment]

from .lead_mapping import DEFAULT_EVAL_LEAD_INDEX
from .peak_utils import pick_lead


def _to_numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _compute_psd(signal_1d: np.ndarray, fs_hz: float, nperseg: int | None = None) -> np.ndarray:
    x = np.asarray(signal_1d, dtype=np.float64)
    seg = int(nperseg) if nperseg is not None else min(1024, max(64, x.shape[0] // 2))
    if welch is not None:
        _, pxx = welch(x, fs=fs_hz, nperseg=seg, noverlap=seg // 2, scaling="density")
        return np.asarray(pxx, dtype=np.float64)

    fft = np.fft.rfft(x)
    return (np.abs(fft) ** 2) / max(1, x.shape[0])


def _pearson(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> float:
    if x.size == 0 or y.size == 0 or x.size != y.size:
        return float("nan")
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    den = math.sqrt(float(np.sum(xc**2) * np.sum(yc**2) + eps))
    if den <= 0:
        return float("nan")
    return float(np.sum(xc * yc) / den)


def compute_frequency_metrics(
    clean: torch.Tensor | np.ndarray,
    reconstructed: torch.Tensor | np.ndarray,
    *,
    fs_hz: float,
    lead_index: int = DEFAULT_EVAL_LEAD_INDEX,
    nperseg: int | None = None,
) -> dict[str, float]:
    """
    Compute PSD-based frequency preservation metrics.

    Literature rationale:
    - Frequency-domain fidelity complements time-domain reconstruction metrics and
      is commonly used in ECG denoising studies to verify that noise suppression
      does not distort spectral content required for morphology interpretation.

    Mathematical definitions:
    - psd_similarity = Pearson(PSD_clean, PSD_reconstructed), where PSD is estimated
      with Welch's method (`scipy.signal.welch`, scaling='density').
    - spectral_distance = ||PSD_clean_norm - PSD_reconstructed_norm||_2, where each
      PSD vector is normalized to unit sum before L2 distance.

    Welch parameters (when SciPy is available):
    - fs = `fs_hz`
    - nperseg = min(1024, max(64, len(signal)//2)) unless overridden
    - noverlap = nperseg // 2
    - nfft = SciPy default (equal to nperseg unless explicitly set)

    Units:
    - psd_similarity: unitless correlation coefficient in [-1, 1].
    - spectral_distance: unitless L2 distance between normalized PSD vectors.

    Assumptions:
    - Input shape is `(T, L)` or `(B, T, L)` in PTB-XL `(time, lead)` layout.
    - Default lead index 1 corresponds to PTB-XL Lead II.
    - Clean and reconstructed signals share sampling rate `fs_hz`.

    Failure behavior:
    - If PSD estimation fails or vectors are empty, per-record values are NaN.
    - Returned metrics use nanmean across records with valid values; NaNs are
      excluded from means but preserved through success/failure counters.
    - Metrics are conditional on successful PSD computation; success rate must
      be reported alongside mean metric values.
    """
    clean_np = _to_numpy(clean)
    recon_np = _to_numpy(reconstructed)
    if clean_np.shape != recon_np.shape:
        raise ValueError(f"shape mismatch clean={clean_np.shape} reconstructed={recon_np.shape}")

    if clean_np.ndim == 2:
        clean_np = clean_np[None, ...]
        recon_np = recon_np[None, ...]
    if clean_np.ndim != 3:
        raise ValueError(f"expected rank-2 or rank-3 ECG tensors, got {clean_np.shape}")

    similarities: list[float] = []
    distances: list[float] = []
    total_records = int(clean_np.shape[0])
    success_records = 0

    for batch_idx in range(total_records):
        clean_lead = pick_lead(clean_np[batch_idx], lead_index=lead_index)
        recon_lead = pick_lead(recon_np[batch_idx], lead_index=lead_index)
        try:
            if clean_lead.size == 0 or recon_lead.size == 0:
                similarities.append(float("nan"))
                distances.append(float("nan"))
                continue
            clean_psd = _compute_psd(clean_lead, fs_hz=fs_hz, nperseg=nperseg)
            recon_psd = _compute_psd(recon_lead, fs_hz=fs_hz, nperseg=nperseg)
        except Exception:
            similarities.append(float("nan"))
            distances.append(float("nan"))
            continue
        n = min(clean_psd.size, recon_psd.size)
        if n <= 0:
            similarities.append(float("nan"))
            distances.append(float("nan"))
            continue
        clean_psd = clean_psd[:n]
        recon_psd = recon_psd[:n]

        sim = _pearson(clean_psd, recon_psd)
        clean_norm = clean_psd / (float(np.sum(clean_psd)) + 1e-12)
        recon_norm = recon_psd / (float(np.sum(recon_psd)) + 1e-12)
        dist = float(np.linalg.norm(clean_norm - recon_norm, ord=2))
        similarities.append(sim)
        distances.append(dist)
        if np.isfinite(sim) and np.isfinite(dist):
            success_records += 1

    def _nanmean(values: list[float]) -> float:
        arr = np.asarray(values, dtype=np.float64)
        if np.all(~np.isfinite(arr)):
            return float("nan")
        return float(np.nanmean(arr))

    failed_records = total_records - success_records
    success_rate = float(success_records / total_records) if total_records > 0 else float("nan")

    return {
        "psd_similarity": _nanmean(similarities),
        "spectral_distance": _nanmean(distances),
        "frequency_total_records": float(total_records),
        "frequency_success_records": float(success_records),
        "frequency_failed_records": float(failed_records),
        "frequency_success_rate": success_rate,
    }

from __future__ import annotations

import math

import numpy as np
import torch

from .lead_mapping import DEFAULT_EVAL_LEAD_INDEX
from .peak_utils import (
    DEFAULT_PEAK_MATCH_TOLERANCE_MS,
    detect_r_peaks,
    match_r_peaks,
    pick_lead,
    tolerance_samples_from_ms,
)


def _to_numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _pearson(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> float:
    if x.size == 0 or y.size == 0 or x.size != y.size:
        return float("nan")
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    den = math.sqrt(float(np.sum(xc**2) * np.sum(yc**2) + eps))
    if den <= 0.0:
        return float("nan")
    return float(np.sum(xc * yc) / den)


def compute_fiducial_metrics(
    clean: torch.Tensor | np.ndarray,
    reconstructed: torch.Tensor | np.ndarray,
    *,
    fs_hz: float,
    lead_index: int = DEFAULT_EVAL_LEAD_INDEX,
    peak_match_tolerance_ms: float = DEFAULT_PEAK_MATCH_TOLERANCE_MS,
    fiducial_window_ms: float = 80.0,
) -> dict[str, float]:
    """
    Compute fiducial-preservation metrics centered on R-peaks.

    Literature rationale:
    - Fiducial-centric evaluation follows IRM-style analyses that quantify
      local landmark preservation, which global PCC/RMSE cannot guarantee.

    Workflow:
    1. Detect R-peaks in clean and reconstructed signals.
    2. Match peaks using nearest-neighbor matching with `peak_match_tolerance_ms`.
    3. Compute timing/amplitude errors and local Pearson correlation on matched peaks.

    Mathematical definitions:
    - r_peak_timing_error_ms = mean(|t_clean - t_recon|) over matched R-peaks.
    - r_peak_amplitude_error = mean(|A_clean(R) - A_recon(R)|) over matched R-peaks.
    - fiducial_pcc = Pearson correlation of concatenated windows centered at matched R-peaks.

    Units:
    - r_peak_timing_error_ms: milliseconds.
    - r_peak_amplitude_error: signal amplitude units (normalized-space if inputs are normalized).
    - fiducial_pcc: unitless correlation coefficient.

    Assumptions:
    - Input shape is `(T, L)` or `(B, T, L)` in PTB-XL `(time, lead)` layout.
    - Default lead index 1 corresponds to PTB-XL Lead II.
    - Fiducial windows are symmetric around each matched R-peak (`fiducial_window_ms`).

    Failure behavior:
    - No matched peak pairs for a record -> record counted as failed; per-record metrics are NaN.
    - Failed records contribute to `fiducial_failed_records`.
    - Returned metric values use nanmean across valid record-level values; NaNs are
      excluded from means but preserved through success/failure counters.
    - Metrics are conditional on successful signal delineation; success rate must
      be reported alongside mean error.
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

    tolerance_samples = tolerance_samples_from_ms(peak_match_tolerance_ms, fs_hz)
    half_window = max(1, int((fiducial_window_ms / 1000.0) * fs_hz / 2.0))

    timing_errors_ms: list[float] = []
    amp_errors: list[float] = []
    fiducial_pccs: list[float] = []
    beat_coverage_ratios: list[float] = []
    total_records = int(clean_np.shape[0])
    success_records = 0

    for batch_idx in range(total_records):
        clean_lead = pick_lead(clean_np[batch_idx], lead_index=lead_index)
        recon_lead = pick_lead(recon_np[batch_idx], lead_index=lead_index)

        clean_r_peaks = detect_r_peaks(clean_lead, fs_hz=fs_hz)
        recon_r_peaks = detect_r_peaks(recon_lead, fs_hz=fs_hz)
        matched_pairs = match_r_peaks(
            clean_r_peaks,
            recon_r_peaks,
            tolerance_samples=tolerance_samples,
        )
        if clean_r_peaks.size > 0:
            beat_coverage_ratios.append(float(len(matched_pairs)) / float(clean_r_peaks.size))
        else:
            beat_coverage_ratios.append(float("nan"))

        if not matched_pairs:
            timing_errors_ms.append(float("nan"))
            amp_errors.append(float("nan"))
            fiducial_pccs.append(float("nan"))
            continue

        success_records += 1

        dt_ms = [abs(c_peak - r_peak) * 1000.0 / fs_hz for c_peak, r_peak in matched_pairs]
        timing_errors_ms.append(float(np.mean(dt_ms)))

        amp = [abs(float(clean_lead[c_peak]) - float(recon_lead[r_peak])) for c_peak, r_peak in matched_pairs]
        amp_errors.append(float(np.mean(amp)))

        clean_windows: list[np.ndarray] = []
        recon_windows: list[np.ndarray] = []
        for c_peak, r_peak in matched_pairs:
            c0 = max(0, c_peak - half_window)
            c1 = min(clean_lead.shape[0], c_peak + half_window + 1)
            r0 = max(0, r_peak - half_window)
            r1 = min(recon_lead.shape[0], r_peak + half_window + 1)
            win_len = min(c1 - c0, r1 - r0)
            if win_len <= 2:
                continue
            clean_windows.append(clean_lead[c0 : c0 + win_len])
            recon_windows.append(recon_lead[r0 : r0 + win_len])

        if not clean_windows or not recon_windows:
            fiducial_pccs.append(float("nan"))
        else:
            fiducial_pccs.append(_pearson(np.concatenate(clean_windows), np.concatenate(recon_windows)))

    failed_records = total_records - success_records

    def _nanmean(values: list[float]) -> float:
        arr = np.asarray(values, dtype=np.float64)
        if np.all(~np.isfinite(arr)):
            return float("nan")
        return float(np.nanmean(arr))

    success_rate = float(success_records / total_records) if total_records > 0 else float("nan")

    return {
        "r_peak_timing_error_ms": _nanmean(timing_errors_ms),
        "r_peak_amplitude_error": _nanmean(amp_errors),
        "fiducial_pcc": _nanmean(fiducial_pccs),
        "beat_coverage_ratio": _nanmean(beat_coverage_ratios),
        "fiducial_beat_coverage_ratio": _nanmean(beat_coverage_ratios),
        "fiducial_total_records": float(total_records),
        "fiducial_success_records": float(success_records),
        "fiducial_failed_records": float(failed_records),
        "fiducial_success_rate": success_rate,
    }

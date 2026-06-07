from __future__ import annotations

import numpy as np
import torch

try:
    import neurokit2 as nk
except Exception:  # pragma: no cover - optional dependency
    nk = None  # type: ignore[assignment]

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


def _extract_beat_intervals_ms(
    ecg_1d: np.ndarray,
    fs_hz: float,
) -> dict[int, dict[str, float]]:
    """
    Delineate ECG beats and return interval values keyed by R-peak sample index.

    Each beat entry may contain any subset of:
    - pr_ms
    - qrs_ms
    - qt_ms
    - qtc_ms

    QTc uses Bazett correction: QTc_ms = (QT_sec / sqrt(RR_sec)) * 1000.
    """
    if nk is None:
        return {}

    try:
        _, rpeaks = nk.ecg_peaks(ecg_1d, sampling_rate=fs_hz)
        _, waves = nk.ecg_delineate(ecg_1d, rpeaks=rpeaks, sampling_rate=fs_hz, method="dwt", show=False)
    except Exception:
        return {}

    p_onsets = np.asarray(waves.get("ECG_P_Onsets", []), dtype=np.float64)
    r_onsets = np.asarray(waves.get("ECG_R_Onsets", []), dtype=np.float64)
    r_offsets = np.asarray(waves.get("ECG_R_Offsets", []), dtype=np.float64)
    t_offsets = np.asarray(waves.get("ECG_T_Offsets", []), dtype=np.float64)
    r_locs = np.asarray(rpeaks.get("ECG_R_Peaks", []), dtype=np.float64)

    p_onsets = p_onsets[np.isfinite(p_onsets)]
    r_onsets = r_onsets[np.isfinite(r_onsets)]
    r_offsets = r_offsets[np.isfinite(r_offsets)]
    t_offsets = t_offsets[np.isfinite(t_offsets)]
    r_locs = r_locs[np.isfinite(r_locs)].astype(np.int64)

    if r_locs.size == 0:
        return {}

    beat_map: dict[int, dict[str, float]] = {}
    rr_samples = np.diff(r_locs) if r_locs.size > 1 else np.array([], dtype=np.float64)

    for beat_idx, r_peak in enumerate(r_locs):
        intervals: dict[str, float] = {}

        if beat_idx < len(p_onsets) and beat_idx < len(r_onsets):
            pr_samples = max(float(r_onsets[beat_idx] - p_onsets[beat_idx]), 0.0)
            intervals["pr_ms"] = (pr_samples / fs_hz) * 1000.0

        if beat_idx < len(r_onsets) and beat_idx < len(r_offsets):
            qrs_samples = max(float(r_offsets[beat_idx] - r_onsets[beat_idx]), 0.0)
            intervals["qrs_ms"] = (qrs_samples / fs_hz) * 1000.0

        if beat_idx < len(r_onsets) and beat_idx < len(t_offsets):
            qt_samples = max(float(t_offsets[beat_idx] - r_onsets[beat_idx]), 0.0)
            intervals["qt_ms"] = (qt_samples / fs_hz) * 1000.0

            if beat_idx < len(rr_samples):
                rr_sec = max(float(rr_samples[beat_idx]) / fs_hz, 1e-6)
                qt_sec = qt_samples / fs_hz
                intervals["qtc_ms"] = (qt_sec / np.sqrt(rr_sec)) * 1000.0

        if intervals:
            beat_map[int(r_peak)] = intervals

    return beat_map


def _matched_interval_errors_ms(
    clean_intervals: dict[int, dict[str, float]],
    recon_intervals: dict[int, dict[str, float]],
    matched_pairs: list[tuple[int, int]],
    interval_key: str,
) -> list[float]:
    """Compute absolute interval errors for one interval type on R-peak-matched beats."""
    errors: list[float] = []
    for clean_r_peak, recon_r_peak in matched_pairs:
        clean_beat = clean_intervals.get(clean_r_peak)
        recon_beat = recon_intervals.get(recon_r_peak)
        if clean_beat is None or recon_beat is None:
            continue
        if interval_key not in clean_beat or interval_key not in recon_beat:
            continue
        errors.append(abs(float(clean_beat[interval_key]) - float(recon_beat[interval_key])))
    return errors


def _record_morphology_success(matched_pairs: list[tuple[int, int]], *error_lists: list[float]) -> bool:
    """Success if at least one valid interval comparison exists on matched beats."""
    if not matched_pairs:
        return False
    return any(len(errors) > 0 for errors in error_lists)


def compute_morphology_metrics(
    clean: torch.Tensor | np.ndarray,
    reconstructed: torch.Tensor | np.ndarray,
    *,
    fs_hz: float,
    lead_index: int = DEFAULT_EVAL_LEAD_INDEX,
    peak_match_tolerance_ms: float = DEFAULT_PEAK_MATCH_TOLERANCE_MS,
) -> dict[str, float]:
    """
    Compute morphology interval preservation errors using R-peak-matched beats.

    Literature rationale:
    - PR/QRS/QT/QTc preservation is reported in reconstruction papers such as
      MC-MAE and ECGrecover as evidence that waveform restoration preserves
      clinically relevant timing features beyond global similarity metrics.

    Workflow:
    1. Detect R-peaks in clean and reconstructed signals.
    2. Match peaks with nearest-neighbor tolerance (`peak_match_tolerance_ms`).
    3. Delineate beats independently in clean and reconstructed signals.
    4. Compare interval values only on matched beats.

    Mathematical definitions (matched-beat mean absolute error):
    - pr_error_ms = mean(|PR_clean - PR_recon|) over matched beats with valid PR
    - qrs_error_ms = mean(|QRS_clean - QRS_recon|) over matched beats with valid QRS
    - qt_error_ms = mean(|QT_clean - QT_recon|) over matched beats with valid QT
    - qtc_error_ms = mean(|QTc_clean - QTc_recon|) over matched beats with valid QTc

    Units:
    - All interval errors are reported in milliseconds (ms).

    Assumptions:
    - Input shape is `(T, L)` or `(B, T, L)` in PTB-XL `(time, lead)` layout.
    - Default lead index 1 corresponds to PTB-XL Lead II.
    - Intervals are computed with NeuroKit2 DWT delineation.
    - QTc uses Bazett correction.

    Failure behavior:
    - Delineation or peak detection failure for a record -> record counted as failed.
    - No matched peaks -> record counted as failed; interval metrics are NaN for that record.
    - Failed records are included in `morphology_failed_records`.
    - Returned interval metrics use nanmean across valid record-level values; NaNs are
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

    pr_errors: list[float] = []
    qrs_errors: list[float] = []
    qt_errors: list[float] = []
    qtc_errors: list[float] = []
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

        clean_intervals = _extract_beat_intervals_ms(clean_lead, fs_hz=fs_hz)
        recon_intervals = _extract_beat_intervals_ms(recon_lead, fs_hz=fs_hz)

        pr_errs = _matched_interval_errors_ms(clean_intervals, recon_intervals, matched_pairs, "pr_ms")
        qrs_errs = _matched_interval_errors_ms(clean_intervals, recon_intervals, matched_pairs, "qrs_ms")
        qt_errs = _matched_interval_errors_ms(clean_intervals, recon_intervals, matched_pairs, "qt_ms")
        qtc_errs = _matched_interval_errors_ms(clean_intervals, recon_intervals, matched_pairs, "qtc_ms")

        if _record_morphology_success(matched_pairs, pr_errs, qrs_errs, qt_errs, qtc_errs):
            success_records += 1
            pr_errors.append(float(np.mean(pr_errs)) if pr_errs else float("nan"))
            qrs_errors.append(float(np.mean(qrs_errs)) if qrs_errs else float("nan"))
            qt_errors.append(float(np.mean(qt_errs)) if qt_errs else float("nan"))
            qtc_errors.append(float(np.mean(qtc_errs)) if qtc_errs else float("nan"))
        else:
            pr_errors.append(float("nan"))
            qrs_errors.append(float("nan"))
            qt_errors.append(float("nan"))
            qtc_errors.append(float("nan"))

    failed_records = total_records - success_records

    def _nanmean(values: list[float]) -> float:
        arr = np.asarray(values, dtype=np.float64)
        if np.all(~np.isfinite(arr)):
            return float("nan")
        return float(np.nanmean(arr))

    success_rate = float(success_records / total_records) if total_records > 0 else float("nan")

    return {
        "pr_error_ms": _nanmean(pr_errors),
        "qrs_error_ms": _nanmean(qrs_errors),
        "qt_error_ms": _nanmean(qt_errors),
        "qtc_error_ms": _nanmean(qtc_errors),
        "beat_coverage_ratio": _nanmean(beat_coverage_ratios),
        "morphology_beat_coverage_ratio": _nanmean(beat_coverage_ratios),
        "morphology_total_records": float(total_records),
        "morphology_success_records": float(success_records),
        "morphology_failed_records": float(failed_records),
        "morphology_success_rate": success_rate,
    }

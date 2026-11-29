from __future__ import annotations

import numpy as np
import torch
import warnings

try:
    import neurokit2 as nk
except Exception:  # pragma: no cover - optional dependency
    nk = None  # type: ignore[assignment]

from .lead_mapping import DEFAULT_EVAL_LEAD_INDEX
from .morphology_diagnostics import empty_morphology_diagnostics, morphology_diagnostics_to_floats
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
    diag_accum: dict[str, int] | None = None,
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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, rpeaks = nk.ecg_peaks(ecg_1d, sampling_rate=fs_hz)
            _, waves = nk.ecg_delineate(ecg_1d, rpeaks=rpeaks, sampling_rate=fs_hz, method="dwt", show=False)
    except Exception:
        return {}

    p_onsets = np.asarray(waves.get("ECG_P_Onsets", []), dtype=np.float64)
    q_onsets = np.asarray(waves.get("ECG_Q_Onsets", []), dtype=np.float64)
    r_onsets = np.asarray(waves.get("ECG_R_Onsets", []), dtype=np.float64)
    r_offsets = np.asarray(waves.get("ECG_R_Offsets", []), dtype=np.float64)
    s_offsets = np.asarray(waves.get("ECG_S_Offsets", []), dtype=np.float64)
    t_offsets = np.asarray(waves.get("ECG_T_Offsets", []), dtype=np.float64)
    r_locs = np.asarray(rpeaks.get("ECG_R_Peaks", []), dtype=np.float64)

    r_locs = r_locs[np.isfinite(r_locs)].astype(np.int64)

    if r_locs.size == 0:
        return {}

    expected = int(r_locs.size)

    def _align_wave_array(arr: np.ndarray) -> np.ndarray:
        """Pad or truncate to R-peak count; preserve beat index, fill missing with NaN."""
        out = np.full(expected, np.nan, dtype=np.float64)
        if arr.size == 0:
            return out
        n = min(arr.size, expected)
        out[:n] = arr[:n]
        return out

    p_onsets = _align_wave_array(p_onsets)
    q_onsets = _align_wave_array(q_onsets)
    r_onsets = _align_wave_array(r_onsets)
    r_offsets = _align_wave_array(r_offsets)
    s_offsets = _align_wave_array(s_offsets)
    t_offsets = _align_wave_array(t_offsets)

    def _safe_value(arr: np.ndarray, idx: int) -> float:
        if idx < 0 or idx >= arr.size:
            return float("nan")
        return float(arr[idx])

    beat_map: dict[int, dict[str, float]] = {}
    rr_samples = np.diff(r_locs) if r_locs.size > 1 else np.array([], dtype=np.float64)

    if diag_accum is not None:
        diag_accum["morph_diag_total_detected_r_peaks"] += int(r_locs.size)

    for beat_idx, r_peak in enumerate(r_locs):
        intervals: dict[str, float] = {}
        p_on = _safe_value(p_onsets, beat_idx)
        q_on = _safe_value(q_onsets, beat_idx)
        r_on = _safe_value(r_onsets, beat_idx)
        r_off = _safe_value(r_offsets, beat_idx)
        s_off = _safe_value(s_offsets, beat_idx)
        t_off = _safe_value(t_offsets, beat_idx)

        if diag_accum is not None:
            if not np.isfinite(p_on):
                diag_accum["morph_diag_beats_missing_p_onset"] += 1
            if not np.isfinite(q_on):
                diag_accum["morph_diag_beats_missing_q_onset"] += 1
            if not np.isfinite(r_on):
                diag_accum["morph_diag_beats_missing_r_onset"] += 1
            if not np.isfinite(s_off):
                diag_accum["morph_diag_beats_missing_s_offset"] += 1
            if not np.isfinite(t_off):
                diag_accum["morph_diag_beats_missing_t_offset"] += 1

        if np.isfinite(p_on) and np.isfinite(r_on):
            pr_samples = max(float(r_on - p_on), 0.0)
            intervals["pr_ms"] = (pr_samples / fs_hz) * 1000.0

        # Prefer Q/S fiducials; NeuroKit DWT often omits them — fall back to R-onset/R-offset.
        qrs_start = q_on if np.isfinite(q_on) else r_on
        qrs_end = s_off if np.isfinite(s_off) else r_off
        if np.isfinite(qrs_start) and np.isfinite(qrs_end):
            qrs_samples = max(float(qrs_end - qrs_start), 0.0)
            intervals["qrs_ms"] = (qrs_samples / fs_hz) * 1000.0

        qt_start = q_on if np.isfinite(q_on) else r_on
        if np.isfinite(qt_start) and np.isfinite(t_off):
            qt_samples = max(float(t_off - qt_start), 0.0)
            intervals["qt_ms"] = (qt_samples / fs_hz) * 1000.0

            if beat_idx < len(rr_samples):
                rr_sec = max(float(rr_samples[beat_idx]) / fs_hz, 1e-6)
                qt_sec = qt_samples / fs_hz
                intervals["qtc_ms"] = (qt_sec / np.sqrt(rr_sec)) * 1000.0

        if intervals:
            beat_map[int(r_peak)] = intervals

    return beat_map


def _accumulate_matched_interval_diagnostics(
    clean_intervals: dict[int, dict[str, float]],
    recon_intervals: dict[int, dict[str, float]],
    matched_pairs: list[tuple[int, int]],
    diag_accum: dict[str, int],
) -> None:
    """Count matched-beat interval availability without changing metric error lists."""
    interval_specs = (
        ("pr_ms", "morph_diag_beats_with_valid_pr", "morph_diag_beats_skipped_for_pr"),
        ("qrs_ms", "morph_diag_beats_with_valid_qrs", "morph_diag_beats_skipped_for_qrs"),
        ("qt_ms", "morph_diag_beats_with_valid_qt", "morph_diag_beats_skipped_for_qt"),
        ("qtc_ms", "morph_diag_beats_with_valid_qtc", "morph_diag_beats_skipped_for_qtc"),
    )
    for clean_r_peak, recon_r_peak in matched_pairs:
        clean_beat = clean_intervals.get(clean_r_peak)
        recon_beat = recon_intervals.get(recon_r_peak)
        for interval_key, valid_key, skipped_key in interval_specs:
            if clean_beat is None or recon_beat is None:
                diag_accum[skipped_key] += 1
                continue
            if interval_key not in clean_beat or interval_key not in recon_beat:
                diag_accum[skipped_key] += 1
                continue
            diag_accum[valid_key] += 1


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


def _distribution_stats_ms(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "mean_ms": float("nan"),
            "median_ms": float("nan"),
            "std_ms": float("nan"),
            "iqr_ms": float("nan"),
        }
    return {
        "mean_ms": float(np.nanmean(arr)),
        "median_ms": float(np.nanmedian(arr)),
        "std_ms": float(np.nanstd(arr)),
        "iqr_ms": float(np.nanpercentile(arr, 75) - np.nanpercentile(arr, 25)),
    }


def _nanmean_list(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if np.all(~np.isfinite(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def compute_morphology_metrics(
    clean: torch.Tensor | np.ndarray,
    reconstructed: torch.Tensor | np.ndarray,
    *,
    fs_hz: float,
    lead_index: int = DEFAULT_EVAL_LEAD_INDEX,
    peak_match_tolerance_ms: float = DEFAULT_PEAK_MATCH_TOLERANCE_MS,
    collect_diagnostics: bool = False,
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

    Mathematical definitions:
    - Beat-level errors are absolute interval differences on matched beats.
    - Primary reported metrics (`*_error_ms`) are robust medians over valid beat errors.
    - Secondary metrics include mean / median / std / IQR in milliseconds.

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
    - Returned interval metrics exclude invalid beats (NaN delineation points) and
      preserve record-level success/failure counters.
    - Metrics are conditional on successful signal delineation; success rate must
      be reported alongside interval statistics.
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
    diagnostics = empty_morphology_diagnostics() if collect_diagnostics else None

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

        if diagnostics is not None:
            diagnostics["morph_diag_matched_r_peak_pairs"] += int(len(matched_pairs))

        clean_intervals = _extract_beat_intervals_ms(clean_lead, fs_hz=fs_hz, diag_accum=diagnostics)
        recon_intervals = _extract_beat_intervals_ms(recon_lead, fs_hz=fs_hz, diag_accum=diagnostics)

        if diagnostics is not None:
            _accumulate_matched_interval_diagnostics(
                clean_intervals,
                recon_intervals,
                matched_pairs,
                diagnostics,
            )

        pr_errs = _matched_interval_errors_ms(clean_intervals, recon_intervals, matched_pairs, "pr_ms")
        qrs_errs = _matched_interval_errors_ms(clean_intervals, recon_intervals, matched_pairs, "qrs_ms")
        qt_errs = _matched_interval_errors_ms(clean_intervals, recon_intervals, matched_pairs, "qt_ms")
        qtc_errs = _matched_interval_errors_ms(clean_intervals, recon_intervals, matched_pairs, "qtc_ms")

        if _record_morphology_success(matched_pairs, pr_errs, qrs_errs, qt_errs, qtc_errs):
            success_records += 1
            pr_errors.extend(pr_errs)
            qrs_errors.extend(qrs_errs)
            qt_errors.extend(qt_errs)
            qtc_errors.extend(qtc_errs)

    failed_records = total_records - success_records

    success_rate = float(success_records / total_records) if total_records > 0 else float("nan")
    pr_stats = _distribution_stats_ms(pr_errors)
    qrs_stats = _distribution_stats_ms(qrs_errors)
    qt_stats = _distribution_stats_ms(qt_errors)
    qtc_stats = _distribution_stats_ms(qtc_errors)

    out: dict[str, float] = {
        # Primary morphology reporting uses robust median statistics.
        "pr_error_ms": pr_stats["median_ms"],
        "qrs_error_ms": qrs_stats["median_ms"],
        "qt_error_ms": qt_stats["median_ms"],
        "qtc_error_ms": qtc_stats["median_ms"],
        # Secondary and distributional morphology statistics.
        "pr_error_mean_ms": pr_stats["mean_ms"],
        "pr_error_median_ms": pr_stats["median_ms"],
        "pr_error_std_ms": pr_stats["std_ms"],
        "pr_error_iqr_ms": pr_stats["iqr_ms"],
        "qrs_error_mean_ms": qrs_stats["mean_ms"],
        "qrs_error_median_ms": qrs_stats["median_ms"],
        "qrs_error_std_ms": qrs_stats["std_ms"],
        "qrs_error_iqr_ms": qrs_stats["iqr_ms"],
        "qt_error_mean_ms": qt_stats["mean_ms"],
        "qt_error_median_ms": qt_stats["median_ms"],
        "qt_error_std_ms": qt_stats["std_ms"],
        "qt_error_iqr_ms": qt_stats["iqr_ms"],
        "qtc_error_mean_ms": qtc_stats["mean_ms"],
        "qtc_error_median_ms": qtc_stats["median_ms"],
        "qtc_error_std_ms": qtc_stats["std_ms"],
        "qtc_error_iqr_ms": qtc_stats["iqr_ms"],
        "beat_coverage_ratio": _nanmean_list(beat_coverage_ratios),
        "morphology_beat_coverage_ratio": _nanmean_list(beat_coverage_ratios),
        "morphology_total_records": float(total_records),
        "morphology_success_records": float(success_records),
        "morphology_failed_records": float(failed_records),
        "morphology_success_rate": success_rate,
    }
    if diagnostics is not None:
        out.update(morphology_diagnostics_to_floats(diagnostics))
    return out

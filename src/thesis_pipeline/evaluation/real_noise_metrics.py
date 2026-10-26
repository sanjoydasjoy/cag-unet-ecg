"""Reference-free metrics for real noisy recordings (no clean signal exists).

Every metric is computed identically for the device-filtered input and for each model's output, so models are
compared with each other and with "no denoising" on the same records:

* ``lead_consistency_mv``: mean RMS residual of the Einthoven / Goldberger relations (the recorded input satisfies
  them to quantization level; a physically valid output must too).
* ``beat_residual_mv``: RMS of the signal minus its beat-synchronous median template (remaining beat-to-beat
  variation, mostly noise; lower = cleaner, but over-smoothing also lowers it, hence the next metric).
* ``qrs_amp_ratio``: median over leads of the output / input QRS peak-to-peak amplitude around the input's beats
  (1 = QRS amplitude preserved; << 1 = the model flattens the ECG).
* ``qrs_ms`` / ``qt_ms`` / ``pr_ms``: lead II intervals (neurokit2 DWT delineation, median over beats), compared
  later with the device algorithm's (GE 12SL) values from PTB-XL+.
"""

from __future__ import annotations

import warnings

import numpy as np

from thesis_pipeline.evaluation.lead_consistency import lead_consistency_residuals
from thesis_pipeline.evaluation.realism import beat_residual, detect_beats

LEAD_II = 1
QRS_HALF_WINDOW_S = 0.06


def lead_consistency_mv(ecg_mv: np.ndarray) -> float:
    return float(lead_consistency_residuals(ecg_mv)["mean_rms"])


def beat_residual_mv(ecg_mv: np.ndarray, fs: float) -> float:
    res = beat_residual(ecg_mv, fs)
    return float("nan") if res is None else float(np.sqrt(np.mean(res.residual**2)))


def qrs_amp_ratio(output_mv: np.ndarray, input_mv: np.ndarray, beats: np.ndarray, fs: float) -> float:
    half = int(QRS_HALF_WINDOW_S * fs)
    t = input_mv.shape[0]
    beats = [int(b) for b in beats if half <= b < t - half]
    if len(beats) < 2:
        return float("nan")
    ratios = []
    for c in range(input_mv.shape[1]):
        amp_in = np.median([np.ptp(input_mv[b - half : b + half, c]) for b in beats])
        amp_out = np.median([np.ptp(output_mv[b - half : b + half, c]) for b in beats])
        if amp_in > 0.05:  # leads with a visible QRS only (> 0.05 mV)
            ratios.append(amp_out / amp_in)
    return float(np.median(ratios)) if ratios else float("nan")


def lead_ii_intervals_ms(ecg_mv: np.ndarray, fs: float) -> tuple[float, float, float]:
    """(QRS, QT, PR) in ms from lead II; NaN where delineation fails."""
    import neurokit2 as nk

    sig = np.asarray(ecg_mv[:, LEAD_II], np.float64)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, info = nk.ecg_peaks(nk.ecg_clean(sig, sampling_rate=fs), sampling_rate=fs)
            peaks = info["ECG_R_Peaks"]
            if len(peaks) < 3:
                return float("nan"), float("nan"), float("nan")
            _, w = nk.ecg_delineate(sig, peaks, sampling_rate=fs, method="dwt")
    except Exception:  # neurokit raises on degenerate signals; treat as a delineation failure
        return float("nan"), float("nan"), float("nan")

    def dur(a: str, b: str) -> float:
        x = (np.asarray(w.get(a, []), float) - np.asarray(w.get(b, []), float)) / fs * 1000.0
        x = x[np.isfinite(x) & (x > 0)]
        return float(np.median(x)) if x.size else float("nan")

    return dur("ECG_R_Offsets", "ECG_R_Onsets"), dur("ECG_T_Offsets", "ECG_R_Onsets"), dur("ECG_R_Onsets", "ECG_P_Onsets")


def record_metrics(output_mv: np.ndarray, input_mv: np.ndarray, fs: float, with_intervals: bool = True) -> dict[str, float]:
    """All reference-free metrics of one (T, 12) signal; ``output_mv is input_mv`` gives the input's own row."""
    beats = detect_beats(input_mv, fs)
    out = {
        "lead_consistency_mv": lead_consistency_mv(output_mv),
        "beat_residual_mv": beat_residual_mv(output_mv, fs),
        "qrs_amp_ratio": qrs_amp_ratio(output_mv, input_mv, beats, fs),
    }
    if with_intervals:
        out["qrs_ms"], out["qt_ms"], out["pr_ms"] = lead_ii_intervals_ms(output_mv, fs)
    return out


def _worker(args: tuple[np.ndarray, np.ndarray, float, bool]) -> dict[str, float]:
    return record_metrics(*args)

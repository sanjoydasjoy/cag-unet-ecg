"""Shared R-peak detection and beat matching utilities for evaluation metrics."""

from __future__ import annotations

import numpy as np

try:
    import neurokit2 as nk
except Exception:  # pragma: no cover - optional dependency
    nk = None  # type: ignore[assignment]

try:
    from scipy.signal import find_peaks
except Exception:  # pragma: no cover - optional dependency
    find_peaks = None  # type: ignore[assignment]

# Default peak-matching tolerance for thesis-grade evaluation (milliseconds).
DEFAULT_PEAK_MATCH_TOLERANCE_MS = 50.0


def pick_lead(sig: np.ndarray, lead_index: int) -> np.ndarray:
    """Extract one lead from `(T, L)` or return rank-1 signal unchanged."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        idx = max(0, min(lead_index, arr.shape[1] - 1))
        return arr[:, idx]
    raise ValueError(f"expected rank 1/2 for ECG lead extraction, got shape={arr.shape}")


def tolerance_samples_from_ms(peak_match_tolerance_ms: float, fs_hz: float) -> int:
    """Convert peak matching tolerance from milliseconds to sample indices."""
    return max(1, int((peak_match_tolerance_ms / 1000.0) * fs_hz))


def detect_r_peaks(ecg_1d: np.ndarray, fs_hz: float) -> np.ndarray:
    """
    Detect R-peaks in a 1D ECG trace.

    Preference order:
    1. NeuroKit2 `ecg_peaks`
    2. SciPy `find_peaks` fallback (minimum distance 200 ms)

    Returns sorted unique sample indices. Empty array on failure.
    """
    if nk is not None:
        try:
            _, rpeaks = nk.ecg_peaks(ecg_1d, sampling_rate=fs_hz)
            peaks = np.asarray(rpeaks.get("ECG_R_Peaks", []), dtype=np.int64)
            peaks = peaks[(peaks >= 0) & (peaks < ecg_1d.shape[0])]
            if peaks.size > 0:
                return np.unique(peaks)
        except Exception:
            pass

    if find_peaks is not None:
        distance = max(1, int(0.2 * fs_hz))
        peaks, _ = find_peaks(ecg_1d, distance=distance)
        peaks = np.asarray(peaks, dtype=np.int64)
        return peaks[(peaks >= 0) & (peaks < ecg_1d.shape[0])]

    return np.array([], dtype=np.int64)


def match_r_peaks(
    reference_peaks: np.ndarray,
    query_peaks: np.ndarray,
    *,
    tolerance_samples: int,
) -> list[tuple[int, int]]:
    """
    Match clean/reference R-peaks to reconstructed/query R-peaks.

    Algorithm (greedy nearest-neighbor, reference-driven):
    - Iterate reference peaks in temporal order.
    - For each reference peak, select the nearest unused query peak.
    - Accept the pair only if |t_ref - t_query| <= tolerance_samples.

    Extra/missing peaks:
    - Missing query peaks -> reference peak remains unmatched (ignored).
    - Extra query peaks -> never selected unless they are nearest to some reference.
    - If nearest query peak is already used, the reference peak is skipped.
    - Out-of-tolerance nearest peaks are skipped.

    Returns list of `(reference_peak_sample, query_peak_sample)` pairs.
    """
    reference = np.asarray(reference_peaks, dtype=np.int64)
    query = np.asarray(query_peaks, dtype=np.int64)
    if reference.size == 0 or query.size == 0:
        return []

    pairs: list[tuple[int, int]] = []
    query_used: set[int] = set()
    for ref_peak in reference:
        idx = int(np.argmin(np.abs(query - ref_peak)))
        q_peak = int(query[idx])
        if idx in query_used:
            continue
        if abs(q_peak - int(ref_peak)) <= tolerance_samples:
            pairs.append((int(ref_peak), q_peak))
            query_used.add(idx)
    return pairs

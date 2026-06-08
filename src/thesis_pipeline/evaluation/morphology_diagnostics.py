"""Morphology evaluation diagnostics (instrumentation only; does not affect metric values)."""

from __future__ import annotations

from typing import Any

MORPH_DIAG_COUNTER_KEYS: tuple[str, ...] = (
    "morph_diag_total_detected_r_peaks",
    "morph_diag_matched_r_peak_pairs",
    "morph_diag_beats_with_valid_pr",
    "morph_diag_beats_with_valid_qrs",
    "morph_diag_beats_with_valid_qt",
    "morph_diag_beats_with_valid_qtc",
    "morph_diag_beats_missing_p_onset",
    "morph_diag_beats_missing_q_onset",
    "morph_diag_beats_missing_r_onset",
    "morph_diag_beats_missing_s_offset",
    "morph_diag_beats_missing_t_offset",
    "morph_diag_beats_skipped_for_pr",
    "morph_diag_beats_skipped_for_qrs",
    "morph_diag_beats_skipped_for_qt",
    "morph_diag_beats_skipped_for_qtc",
)


def empty_morphology_diagnostics() -> dict[str, int]:
    return {key: 0 for key in MORPH_DIAG_COUNTER_KEYS}


def merge_morphology_diagnostics(target: dict[str, int], source: dict[str, int]) -> None:
    for key in MORPH_DIAG_COUNTER_KEYS:
        target[key] += int(source.get(key, 0))


def morphology_diagnostics_to_floats(diag: dict[str, int]) -> dict[str, float]:
    return {key: float(diag.get(key, 0)) for key in MORPH_DIAG_COUNTER_KEYS}


def print_morphology_diagnostics_summary(metrics: dict[str, Any]) -> None:
    """Print compact morphology diagnostics block from aggregated evaluation metrics."""
    def _get(key: str) -> int:
        value = metrics.get(key, 0)
        if isinstance(value, (int, float)):
            return int(value)
        return 0

    print("", flush=True)
    print("MORPH DIAGNOSTICS", flush=True)
    print(f"R peaks detected      : {_get('morph_diag_total_detected_r_peaks')}", flush=True)
    print(f"Matched peaks         : {_get('morph_diag_matched_r_peak_pairs')}", flush=True)
    print("", flush=True)
    print(f"Valid PR beats        : {_get('morph_diag_beats_with_valid_pr')}", flush=True)
    print(f"Valid QRS beats       : {_get('morph_diag_beats_with_valid_qrs')}", flush=True)
    print(f"Valid QT beats        : {_get('morph_diag_beats_with_valid_qt')}", flush=True)
    print(f"Valid QTc beats       : {_get('morph_diag_beats_with_valid_qtc')}", flush=True)
    print("", flush=True)
    print(f"Missing P onset       : {_get('morph_diag_beats_missing_p_onset')}", flush=True)
    print(f"Missing Q onset       : {_get('morph_diag_beats_missing_q_onset')}", flush=True)
    print(f"Missing R onset       : {_get('morph_diag_beats_missing_r_onset')}", flush=True)
    print(f"Missing S offset      : {_get('morph_diag_beats_missing_s_offset')}", flush=True)
    print(f"Missing T offset      : {_get('morph_diag_beats_missing_t_offset')}", flush=True)
    print("", flush=True)
    print(f"Skipped for PR        : {_get('morph_diag_beats_skipped_for_pr')}", flush=True)
    print(f"Skipped for QRS       : {_get('morph_diag_beats_skipped_for_qrs')}", flush=True)
    print(f"Skipped for QT        : {_get('morph_diag_beats_skipped_for_qt')}", flush=True)
    print(f"Skipped for QTc       : {_get('morph_diag_beats_skipped_for_qtc')}", flush=True)
    print("", flush=True)

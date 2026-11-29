from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from .fiducial_metrics import compute_fiducial_metrics
from .frequency_metrics import compute_frequency_metrics
from .lead_mapping import DEFAULT_EVAL_LEAD_INDEX, lead_name_for_index
from .morphology_diagnostics import MORPH_DIAG_COUNTER_KEYS
from .morphology_metrics import compute_morphology_metrics
from .peak_utils import DEFAULT_PEAK_MATCH_TOLERANCE_MS
from .signal_metrics import compute_signal_metrics

# Count metrics that must be summed across validation batches (not averaged).
EVALUATION_SUM_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "morphology_total_records",
        "morphology_success_records",
        "morphology_failed_records",
        "fiducial_total_records",
        "fiducial_success_records",
        "fiducial_failed_records",
        "frequency_total_records",
        "frequency_success_records",
        "frequency_failed_records",
        "morphology_total_records_m2",
        "morphology_success_records_m2",
        "morphology_failed_records_m2",
        "morphology_total_records_corrupted",
        "morphology_success_records_corrupted",
        "morphology_failed_records_corrupted",
        "fiducial_total_records_m2",
        "fiducial_success_records_m2",
        "fiducial_failed_records_m2",
        "fiducial_total_records_corrupted",
        "fiducial_success_records_corrupted",
        "fiducial_failed_records_corrupted",
        "frequency_total_records_m2",
        "frequency_success_records_m2",
        "frequency_failed_records_m2",
        "frequency_total_records_corrupted",
        "frequency_success_records_corrupted",
        "frequency_failed_records_corrupted",
        *MORPH_DIAG_COUNTER_KEYS,
        *[f"{key}_m2" for key in MORPH_DIAG_COUNTER_KEYS],
        *[f"{key}_corrupted" for key in MORPH_DIAG_COUNTER_KEYS],
    }
)

# Success rates are recomputed at epoch level from summed counts.
EVALUATION_DERIVED_RATE_KEYS: dict[str, tuple[str, str]] = {
    "morphology_success_rate": ("morphology_success_records", "morphology_total_records"),
    "fiducial_success_rate": ("fiducial_success_records", "fiducial_total_records"),
    "frequency_success_rate": ("frequency_success_records", "frequency_total_records"),
    "morphology_success_rate_m2": ("morphology_success_records_m2", "morphology_total_records_m2"),
    "morphology_success_rate_corrupted": ("morphology_success_records_corrupted", "morphology_total_records_corrupted"),
    "fiducial_success_rate_m2": ("fiducial_success_records_m2", "fiducial_total_records_m2"),
    "fiducial_success_rate_corrupted": ("fiducial_success_records_corrupted", "fiducial_total_records_corrupted"),
    "frequency_success_rate_m2": ("frequency_success_records_m2", "frequency_total_records_m2"),
    "frequency_success_rate_corrupted": ("frequency_success_records_corrupted", "frequency_total_records_corrupted"),
}


def _to_numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


@dataclass(frozen=True)
class MetricRegistryConfig:
    fs_hz: float = 500.0
    lead_index: int = DEFAULT_EVAL_LEAD_INDEX
    peak_match_tolerance_ms: float = DEFAULT_PEAK_MATCH_TOLERANCE_MS
    include_validation_advanced_metrics: bool = True
    collect_morphology_diagnostics: bool = False


def _nanmean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(~np.isfinite(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _compute_advanced_metrics(
    *,
    clean: np.ndarray,
    reconstructed: np.ndarray,
    config: MetricRegistryConfig,
) -> dict[str, float]:
    morph = compute_morphology_metrics(
        clean=clean,
        reconstructed=reconstructed,
        fs_hz=float(config.fs_hz),
        lead_index=int(config.lead_index),
        peak_match_tolerance_ms=float(config.peak_match_tolerance_ms),
        collect_diagnostics=bool(config.collect_morphology_diagnostics),
    )
    fid = compute_fiducial_metrics(
        clean=clean,
        reconstructed=reconstructed,
        fs_hz=float(config.fs_hz),
        lead_index=int(config.lead_index),
        peak_match_tolerance_ms=float(config.peak_match_tolerance_ms),
    )
    freq = compute_frequency_metrics(
        clean=clean,
        reconstructed=reconstructed,
        fs_hz=float(config.fs_hz),
        lead_index=int(config.lead_index),
    )
    beat_coverage = _nanmean(
        [
            float(morph.get("morphology_beat_coverage_ratio", float("nan"))),
            float(fid.get("fiducial_beat_coverage_ratio", float("nan"))),
        ]
    )
    return {**morph, **fid, **freq, "beat_coverage_ratio": beat_coverage}


def _to_triplet_metrics(
    *,
    m2_metrics: dict[str, float],
    corrupted_metrics: dict[str, float] | None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    keys = set(m2_metrics.keys())
    if corrupted_metrics is not None:
        keys.update(corrupted_metrics.keys())
    for key in keys:
        if key.startswith("morph_diag_"):
            continue
        m2_v = float(m2_metrics.get(key, float("nan")))
        corr_v = float(corrupted_metrics.get(key, float("nan"))) if corrupted_metrics is not None else float("nan")
        delta = (m2_v - corr_v) if (math.isfinite(m2_v) and math.isfinite(corr_v)) else float("nan")
        out[f"{key}_m2"] = m2_v
        out[f"{key}_corrupted"] = corr_v
        out[f"{key}_delta"] = delta
    return out


def compute_training_metrics(
    *,
    clean: torch.Tensor | np.ndarray,
    reconstructed: torch.Tensor | np.ndarray,
    corrupted: torch.Tensor | np.ndarray | None,
) -> dict[str, float]:
    """
    Lightweight per-batch metrics allowed in training epoch execution.

    Returns only:
    pcc, rmse, prd, mae, snr, snr_imp
    """
    signal = compute_signal_metrics(clean=clean, reconstructed=reconstructed, corrupted=corrupted)
    return {
        "pcc": float(signal["pcc"]),
        "corr": float(signal["corr"]),  # backward-compatible alias
        "rmse": float(signal["rmse"]),
        "prd": float(signal["prd"]),
        "mae": float(signal["mae"]),
        "snr": float(signal["snr"]),
        "snr_imp": float(signal["snr_imp"]),
    }


def compute_validation_metrics(
    *,
    clean: torch.Tensor | np.ndarray,
    reconstructed: torch.Tensor | np.ndarray,
    corrupted: torch.Tensor | np.ndarray | None,
    config: MetricRegistryConfig,
) -> dict[str, float]:
    """
    Unified validation/evaluation metrics dictionary.

    Signal metrics are always returned.
    Morphology/Fiducial/Frequency metrics are added when enabled.
    """
    m2_signal = compute_training_metrics(clean=clean, reconstructed=reconstructed, corrupted=corrupted)
    out: dict[str, float] = dict(m2_signal)
    if not config.include_validation_advanced_metrics:
        return out

    clean_np = _to_numpy(clean)
    recon_np = _to_numpy(reconstructed)
    m2_advanced = _compute_advanced_metrics(clean=clean_np, reconstructed=recon_np, config=config)
    m2_metrics = {**m2_signal, **m2_advanced}

    corrupted_metrics: dict[str, float] | None = None
    if corrupted is not None:
        corr_np = _to_numpy(corrupted)
        corr_signal = compute_training_metrics(clean=clean, reconstructed=corrupted, corrupted=corrupted)
        corr_advanced = _compute_advanced_metrics(clean=clean_np, reconstructed=corr_np, config=config)
        corrupted_metrics = {**corr_signal, **corr_advanced}

    out.update(m2_metrics)
    out.update(_to_triplet_metrics(m2_metrics=m2_metrics, corrupted_metrics=corrupted_metrics))
    return out


def evaluation_metadata(config: MetricRegistryConfig) -> dict[str, str | float | int]:
    """Static evaluation metadata for JSON/CSV reporting."""
    return {
        "eval_lead_index": int(config.lead_index),
        "eval_lead_name": lead_name_for_index(int(config.lead_index)),
        "peak_match_tolerance_ms": float(config.peak_match_tolerance_ms),
    }

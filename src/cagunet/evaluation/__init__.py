"""Evaluation metrics package for signal, morphology, fiducial, and frequency domains."""

from .fiducial_metrics import compute_fiducial_metrics
from .frequency_metrics import compute_frequency_metrics
from .lead_mapping import DEFAULT_EVAL_LEAD_INDEX, PTBXL_LEAD_NAMES, lead_name_for_index
from .metric_registry import (
    EVALUATION_DERIVED_RATE_KEYS,
    EVALUATION_SUM_METRIC_KEYS,
    MetricRegistryConfig,
    compute_training_metrics,
    compute_validation_metrics,
    evaluation_metadata,
)
from .morphology_metrics import compute_morphology_metrics
from .peak_utils import DEFAULT_PEAK_MATCH_TOLERANCE_MS, detect_r_peaks, match_r_peaks
from .signal_metrics import compute_signal_metrics

__all__ = [
    "DEFAULT_EVAL_LEAD_INDEX",
    "DEFAULT_PEAK_MATCH_TOLERANCE_MS",
    "EVALUATION_DERIVED_RATE_KEYS",
    "EVALUATION_SUM_METRIC_KEYS",
    "MetricRegistryConfig",
    "PTBXL_LEAD_NAMES",
    "compute_signal_metrics",
    "compute_morphology_metrics",
    "compute_fiducial_metrics",
    "compute_frequency_metrics",
    "compute_training_metrics",
    "compute_validation_metrics",
    "detect_r_peaks",
    "evaluation_metadata",
    "lead_name_for_index",
    "match_r_peaks",
]

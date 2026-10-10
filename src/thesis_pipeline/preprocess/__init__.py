"""Preprocessing utilities (Stage 3).

Active runtime: ``robust_normalize`` (reference-free) + ``device_filter``.
``anchored_normalize`` (clean-anchored statistics) is kept only for the archived
thesis figures; it needs the clean signal and cannot run on real recordings.
"""

from .anchored_normalize import (
    anchored_per_sample_normalize,
    apply_stage3_anchored,
    compute_anchored_normalization_stats,
    invert_anchored_normalization,
    stage3_to_clinical,
)
from .device_filter import DeviceFilterConfig, apply_device_filter
from .robust_normalize import (
    DEFAULT_SCALE_FLOOR_MV,
    apply_stage3_reference_free,
    compute_robust_stats,
    invert_robust_normalization,
    normalize_with_stats,
)

__all__ = [
    "DEFAULT_SCALE_FLOOR_MV",
    "DeviceFilterConfig",
    "anchored_per_sample_normalize",
    "apply_device_filter",
    "apply_stage3_anchored",
    "apply_stage3_reference_free",
    "compute_anchored_normalization_stats",
    "compute_robust_stats",
    "invert_anchored_normalization",
    "invert_robust_normalization",
    "normalize_with_stats",
    "stage3_to_clinical",
]

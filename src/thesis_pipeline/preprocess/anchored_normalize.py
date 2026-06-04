from __future__ import annotations

from typing import Any

import numpy as np
import torch

from thesis_pipeline.pipeline.tensor_layout import N_LEADS, assert_time_lead

Tensor = np.ndarray | torch.Tensor

_IQR_EPS = 1e-8
# Canonical ECG layout (T, C): statistics are computed over time (axis 0), per lead.
_TIME_AXIS = 0


def _is_torch(x: Any) -> bool:
    return isinstance(x, torch.Tensor)


def compute_anchored_normalization_stats(clean_ecg: Tensor) -> tuple[Tensor, Tensor]:
    """Per-lead median/IQR over time from CLEAN ECG only. Layout: (T, C)."""
    if _is_torch(clean_ecg):
        assert_time_lead(clean_ecg, name="clean_ecg")
        median_clean = torch.median(clean_ecg, dim=_TIME_AXIS, keepdim=True).values
        q75 = torch.quantile(clean_ecg, 0.75, dim=_TIME_AXIS, keepdim=True)
        q25 = torch.quantile(clean_ecg, 0.25, dim=_TIME_AXIS, keepdim=True)
        scale = q75 - q25 + _IQR_EPS
        return median_clean, scale

    clean = np.asarray(clean_ecg, dtype=np.float32)
    assert_time_lead(clean, name="clean_ecg")
    median_clean = np.median(clean, axis=_TIME_AXIS, keepdims=True).astype(np.float32)
    q75 = np.quantile(clean, 0.75, axis=_TIME_AXIS, keepdims=True).astype(np.float32)
    q25 = np.quantile(clean, 0.25, axis=_TIME_AXIS, keepdims=True).astype(np.float32)
    scale = (q75 - q25 + _IQR_EPS).astype(np.float32)
    return median_clean, scale


def anchored_per_sample_normalize(
    clean_ecg: Tensor,
    corrupted_ecg: Tensor,
    median_clean: Tensor | None = None,
    scale: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Apply identical anchored transform to clean and corrupted (stats from clean only)."""
    if _is_torch(clean_ecg):
        if not _is_torch(corrupted_ecg):
            raise TypeError("clean_ecg and corrupted_ecg must both be torch tensors")
        assert_time_lead(clean_ecg, name="clean_ecg")
        assert_time_lead(corrupted_ecg, name="corrupted_ecg")
        if median_clean is None or scale is None:
            median_clean, scale = compute_anchored_normalization_stats(clean_ecg)
        clean_norm = (clean_ecg - median_clean) / scale
        corrupted_norm = (corrupted_ecg - median_clean) / scale
        return clean_norm, corrupted_norm, median_clean, scale

    clean = np.asarray(clean_ecg, dtype=np.float32)
    corrupted = np.asarray(corrupted_ecg, dtype=np.float32)
    assert_time_lead(clean, name="clean_ecg")
    assert_time_lead(corrupted, name="corrupted_ecg")
    if clean.shape != corrupted.shape:
        raise ValueError(f"Shape mismatch: clean {clean.shape} vs corrupted {corrupted.shape}")
    if median_clean is None or scale is None:
        median_clean, scale = compute_anchored_normalization_stats(clean)
    clean_norm = ((clean - median_clean) / scale).astype(np.float32)
    corrupted_norm = ((corrupted - median_clean) / scale).astype(np.float32)
    return clean_norm, corrupted_norm, median_clean, scale


def invert_anchored_normalization(
    normalized_ecg: Tensor,
    norm_median: Tensor,
    norm_scale: Tensor,
) -> Tensor:
    """Restore raw amplitude units for clinical evaluation."""
    if _is_torch(normalized_ecg):
        return normalized_ecg * norm_scale + norm_median
    norm = np.asarray(normalized_ecg, dtype=np.float32)
    med = np.asarray(norm_median, dtype=np.float32)
    scl = np.asarray(norm_scale, dtype=np.float32)
    return (norm * scl + med).astype(np.float32)


def apply_stage3_anchored(
    clean_ecg: Tensor,
    corrupted_ecg: Tensor,
) -> dict[str, Tensor]:
    """Stage 3 entry point: anchored normalization (stats from clean only). Layout: (T, C)."""
    clean_norm, corrupted_norm, norm_median, norm_scale = anchored_per_sample_normalize(
        clean_ecg,
        corrupted_ecg,
    )
    return {
        "clean_ecg_normalized": clean_norm,
        "stage3_preprocessed": corrupted_norm,
        "norm_median": norm_median,
        "norm_scale": norm_scale,
    }


def stage3_to_clinical(
    normalized_ecg: Tensor,
    norm_median: Tensor,
    norm_scale: Tensor,
) -> Tensor:
    """Invert Stage 3 for clinical amplitude evaluation."""
    return invert_anchored_normalization(normalized_ecg, norm_median, norm_scale)

"""Reference-free robust normalization (Stage 3, WORK_PLAN 2.1).

Statistics come ONLY from the observed (possibly corrupted) input, so the same
transform is available at deployment where no clean signal exists.

    offset_c = median_t(x_obs[:, c])                       per lead
    scale    = max(median_c(IQR_t(x_obs[:, c])), floor)    one scale shared by all leads
    x_norm   = (x - offset) / scale

A single shared scale preserves amplitude ratios between leads (and thus the
linear lead relationships up to per-lead offsets). Per-lead scaling would inflate
low-amplitude leads up to ~50x on PTB-XL (min per-lead IQR ~0.018 mV). The clean
target is mapped with the observed-input statistics, and the transform is exactly
invertible for evaluation in mV.
"""

from __future__ import annotations

import numpy as np
import torch

from thesis_pipeline.pipeline.tensor_layout import assert_time_lead

DEFAULT_SCALE_FLOOR_MV = 0.01


def compute_robust_stats(observed: np.ndarray, scale_floor: float = DEFAULT_SCALE_FLOOR_MV) -> tuple[np.ndarray, np.ndarray]:
    """Return ``offset`` (1, C) and ``scale`` (1, 1) from a (T, C) observed ECG."""
    x = np.asarray(observed, dtype=np.float64)
    assert_time_lead(x, name="observed_ecg")
    if not np.all(np.isfinite(x)):
        raise ValueError("observed_ecg contains non-finite values")
    offset = np.median(x, axis=0, keepdims=True)
    q75, q25 = np.quantile(x, [0.75, 0.25], axis=0)
    iqr = q75 - q25
    scale = max(float(np.median(iqr)), float(scale_floor))
    return offset.astype(np.float32), np.full((1, 1), scale, dtype=np.float32)


def normalize_with_stats(x: np.ndarray, offset: np.ndarray, scale: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    assert_time_lead(arr, name="ecg")
    return ((arr - offset) / scale).astype(np.float32)


def invert_robust_normalization(
    x_norm: np.ndarray | torch.Tensor,
    offset: np.ndarray | torch.Tensor,
    scale: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Map normalized (T, C) or (B, T, C) tensors back to mV. Stats broadcast over time."""
    if isinstance(x_norm, torch.Tensor):
        return x_norm * scale + offset
    return (np.asarray(x_norm, dtype=np.float32) * np.asarray(scale) + np.asarray(offset)).astype(np.float32)


def apply_stage3_reference_free(
    observed: np.ndarray,
    clean: np.ndarray | None = None,
    scale_floor: float = DEFAULT_SCALE_FLOOR_MV,
) -> dict[str, np.ndarray | None]:
    """Normalize the observed input (and the clean target, if given) with observed-only stats."""
    offset, scale = compute_robust_stats(observed, scale_floor=scale_floor)
    obs_norm = normalize_with_stats(observed, offset, scale)
    clean_norm = None
    if clean is not None:
        clean_arr = np.asarray(clean, dtype=np.float32)
        if clean_arr.shape != obs_norm.shape:
            raise ValueError(f"Shape mismatch: clean {clean_arr.shape} vs observed {obs_norm.shape}")
        clean_norm = normalize_with_stats(clean_arr, offset, scale)
    return {
        "stage3_preprocessed": obs_norm,
        "clean_ecg_normalized": clean_norm,
        "norm_median": offset,
        "norm_scale": scale,
    }

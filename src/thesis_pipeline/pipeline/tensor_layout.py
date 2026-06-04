from __future__ import annotations

import numpy as np
import torch

# Canonical connected-pipeline layout: (time, leads) = (5000, 12) at 500 Hz / 10 s.
N_LEADS = 12
N_SAMPLES_500HZ = 5000
CANONICAL_LAYOUT = "time_lead"  # (T, C)


def to_time_lead(ecg: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Convert ECG to canonical shape (T, C). Accepts (T, C) or (C, T)."""
    if isinstance(ecg, torch.Tensor):
        if ecg.ndim != 2:
            raise ValueError(f"ECG must be 2D; got {tuple(ecg.shape)}")
        if ecg.shape[1] == N_LEADS:
            return ecg
        if ecg.shape[0] == N_LEADS:
            return ecg.transpose(0, 1)
        raise ValueError(f"Cannot map tensor to (T, {N_LEADS}); got {tuple(ecg.shape)}")

    arr = np.asarray(ecg, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"ECG must be 2D; got {arr.shape}")
    if arr.shape[1] == N_LEADS:
        return arr
    if arr.shape[0] == N_LEADS:
        return arr.T.copy()
    raise ValueError(f"Cannot map array to (T, {N_LEADS}); got {arr.shape}")


def assert_time_lead(ecg: np.ndarray | torch.Tensor, *, name: str = "ecg") -> None:
    shape = tuple(ecg.shape)
    if len(shape) != 2 or shape[1] != N_LEADS:
        raise ValueError(f"{name} must have shape (T, {N_LEADS}); got {shape}")

from __future__ import annotations

import numpy as np
import torch


def build_uncertainty_maps(
    stage2_corrupted: np.ndarray | torch.Tensor,
    stage3_preprocessed: np.ndarray | torch.Tensor,
    eps: float = 1e-6,
) -> np.ndarray | torch.Tensor:
    """Lead-wise uncertainty proxy map from Stage2->Stage3 residuals."""
    if isinstance(stage2_corrupted, torch.Tensor):
        if not isinstance(stage3_preprocessed, torch.Tensor):
            raise TypeError("Stage2 and Stage3 tensors must be the same type in torch path.")
        a = stage2_corrupted
        b = stage3_preprocessed
        if tuple(a.shape) != tuple(b.shape):
            raise ValueError(f"Shape mismatch for uncertainty map: {tuple(a.shape)} vs {tuple(b.shape)}")
        delta = torch.abs(a - b)
        scale = torch.std(delta) + eps
        return delta / scale

    a = np.asarray(stage2_corrupted, dtype=np.float32)
    b = np.asarray(stage3_preprocessed, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for uncertainty map: {a.shape} vs {b.shape}")
    delta = np.abs(a - b)
    scale = float(np.std(delta) + eps)
    return (delta / scale).astype(np.float32)

from __future__ import annotations

import numpy as np
import torch


def estimate_epistemic_scores(uncertainty_maps: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Epistemic proxy: temporal variance per lead."""
    if isinstance(uncertainty_maps, torch.Tensor):
        u = uncertainty_maps
        if u.ndim == 1:
            return torch.var(u).reshape(1)
        if u.ndim == 2:
            return torch.var(u, dim=0)
        if u.ndim == 3:
            return torch.var(u, dim=1)
        raise ValueError(f"Unsupported uncertainty map shape: {tuple(u.shape)}")

    u = np.asarray(uncertainty_maps, dtype=np.float32)
    if u.ndim == 1:
        return np.array([float(np.var(u))], dtype=np.float32)
    if u.ndim == 2:
        return np.var(u, axis=0).astype(np.float32)
    if u.ndim == 3:
        return np.var(u, axis=1).astype(np.float32)
    raise ValueError(f"Unsupported uncertainty map shape: {u.shape}")


def estimate_aleatoric_scores(uncertainty_maps: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Aleatoric proxy: temporal mean absolute uncertainty per lead."""
    if isinstance(uncertainty_maps, torch.Tensor):
        u = uncertainty_maps
        if u.ndim == 1:
            return torch.mean(torch.abs(u)).reshape(1)
        if u.ndim == 2:
            return torch.mean(torch.abs(u), dim=0)
        if u.ndim == 3:
            return torch.mean(torch.abs(u), dim=1)
        raise ValueError(f"Unsupported uncertainty map shape: {tuple(u.shape)}")

    u = np.asarray(uncertainty_maps, dtype=np.float32)
    if u.ndim == 1:
        return np.array([float(np.mean(np.abs(u)))], dtype=np.float32)
    if u.ndim == 2:
        return np.mean(np.abs(u), axis=0).astype(np.float32)
    if u.ndim == 3:
        return np.mean(np.abs(u), axis=1).astype(np.float32)
    raise ValueError(f"Unsupported uncertainty map shape: {u.shape}")


def estimate_overlap_representation(corruption_probs: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Simple overlap representation via outer-product coupling."""
    if isinstance(corruption_probs, torch.Tensor):
        p = corruption_probs.reshape(-1)
        return torch.outer(p, p)
    p = np.asarray(corruption_probs, dtype=np.float32).reshape(-1)
    return np.outer(p, p).astype(np.float32)

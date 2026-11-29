from __future__ import annotations

import numpy as np
import torch


def estimate_corruption_probabilities(
    uncertainty_maps: np.ndarray | torch.Tensor,
    eps: float = 1e-6,
) -> np.ndarray | torch.Tensor:
    """Estimate normalized lead-wise corruption probabilities."""
    if isinstance(uncertainty_maps, torch.Tensor):
        u = uncertainty_maps
        if u.ndim == 1:
            scores = torch.mean(u).reshape(1)
        elif u.ndim == 2:
            scores = torch.mean(u, dim=0)
        elif u.ndim == 3:
            scores = torch.mean(u, dim=1)
        else:
            raise ValueError(f"Unsupported uncertainty map shape: {tuple(u.shape)}")
        if scores.ndim == 1:
            scores = scores - torch.max(scores)
            ex = torch.exp(scores)
            probs = ex / (torch.sum(ex) + eps)
        else:
            scores = scores - torch.max(scores, dim=1, keepdim=True).values
            ex = torch.exp(scores)
            probs = ex / (torch.sum(ex, dim=1, keepdim=True) + eps)
        return probs

    u = np.asarray(uncertainty_maps, dtype=np.float32)
    if u.ndim == 1:
        scores = np.array([float(np.mean(u))], dtype=np.float32)
    elif u.ndim == 2:
        scores = np.mean(u, axis=0).astype(np.float32)
    elif u.ndim == 3:
        scores = np.mean(u, axis=1).astype(np.float32)
    else:
        raise ValueError(f"Unsupported uncertainty map shape: {u.shape}")

    if scores.ndim == 1:
        scores = scores - float(np.max(scores))
        ex = np.exp(scores)
        probs = ex / (float(np.sum(ex)) + eps)
    else:
        scores = scores - np.max(scores, axis=1, keepdims=True)
        ex = np.exp(scores)
        probs = ex / (np.sum(ex, axis=1, keepdims=True) + eps)
    return probs.astype(np.float32)

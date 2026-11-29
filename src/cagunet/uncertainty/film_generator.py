from __future__ import annotations

import numpy as np
import torch


def _zscore_torch(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1:
        mu = torch.mean(x)
        sigma = torch.std(x, unbiased=False) + 1e-6
        return (x - mu) / sigma
    if x.ndim == 2:
        mu = torch.mean(x, dim=1, keepdim=True)
        sigma = torch.std(x, dim=1, keepdim=True, unbiased=False) + 1e-6
        return (x - mu) / sigma
    raise ValueError(f"Expected rank-1/2 tensor for z-score, got {tuple(x.shape)}")


def _zscore_numpy(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        mu = float(np.mean(x))
        sigma = float(np.std(x) + 1e-6)
        return (x - mu) / sigma
    if x.ndim == 2:
        mu = np.mean(x, axis=1, keepdims=True)
        sigma = np.std(x, axis=1, keepdims=True) + 1e-6
        return (x - mu) / sigma
    raise ValueError(f"Expected rank-1/2 array for z-score, got {x.shape}")


def generate_film_parameters(
    epistemic_scores: np.ndarray | torch.Tensor,
    aleatoric_scores: np.ndarray | torch.Tensor,
) -> dict[str, np.ndarray | torch.Tensor]:
    """Generate lead-wise FiLM parameters gamma/beta from uncertainty heads."""
    if isinstance(epistemic_scores, torch.Tensor):
        if not isinstance(aleatoric_scores, torch.Tensor):
            raise TypeError("epistemic_scores and aleatoric_scores must be same type")
        e = epistemic_scores
        a = aleatoric_scores
        if e.ndim not in (1, 2) or a.ndim not in (1, 2):
            raise ValueError(f"FiLM inputs must be rank-1 or rank-2; got epistemic={tuple(e.shape)} aleatoric={tuple(a.shape)}")
        if tuple(e.shape) != tuple(a.shape):
            raise ValueError(f"FiLM input size mismatch: epistemic={tuple(e.shape)} aleatoric={tuple(a.shape)}")
        # Use signed, standardized drives so FiLM can both suppress and amplify leads.
        # Prior implementation used abs/var-only positive drives, which constrained modulation.
        z_e = _zscore_torch(e)
        z_a = _zscore_torch(a)
        drive = z_e + 0.5 * z_a
        gamma = 1.0 + 0.5 * torch.tanh(drive)
        beta = 0.25 * torch.tanh(z_a)
        return {"gamma": gamma, "beta": beta}

    e = np.asarray(epistemic_scores, dtype=np.float32)
    a = np.asarray(aleatoric_scores, dtype=np.float32)
    if e.ndim not in (1, 2) or a.ndim not in (1, 2):
        raise ValueError(f"FiLM inputs must be rank-1 or rank-2; got epistemic={e.shape} aleatoric={a.shape}")
    if e.shape != a.shape:
        raise ValueError(f"FiLM input size mismatch: epistemic={e.shape} aleatoric={a.shape}")

    z_e = _zscore_numpy(e)
    z_a = _zscore_numpy(a)
    drive = z_e + 0.5 * z_a
    gamma = 1.0 + 0.5 * np.tanh(drive)
    beta = 0.25 * np.tanh(z_a)
    return {"gamma": gamma.astype(np.float32), "beta": beta.astype(np.float32)}

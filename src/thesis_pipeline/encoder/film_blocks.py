from __future__ import annotations

import numpy as np
import torch


def apply_film(
    x: np.ndarray | torch.Tensor,
    gamma: np.ndarray | torch.Tensor,
    beta: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Apply lead-wise FiLM modulation to T x C tensor."""
    if isinstance(x, torch.Tensor):
        if not isinstance(gamma, torch.Tensor) or not isinstance(beta, torch.Tensor):
            raise TypeError("x/gamma/beta must all be torch tensors in torch path")
        arr = x
        if arr.ndim == 1:
            g = gamma.reshape(-1)
            b = beta.reshape(-1)
            c = int(arr.shape[-1])
            if g.shape[0] != c or b.shape[0] != c:
                raise ValueError(f"FiLM lead size mismatch: tensor leads={c}, gamma={g.shape[0]}, beta={b.shape[0]}")
            return arr * g[0] + b[0]
        if arr.ndim == 2:
            g = gamma.reshape(-1)
            b = beta.reshape(-1)
            c = int(arr.shape[-1])
            if g.shape[0] != c or b.shape[0] != c:
                raise ValueError(f"FiLM lead size mismatch: tensor leads={c}, gamma={g.shape[0]}, beta={b.shape[0]}")
            return arr * g[None, :] + b[None, :]
        if arr.ndim == 3:
            c = int(arr.shape[-1])
            if gamma.ndim == 1 and beta.ndim == 1:
                g = gamma.reshape(-1)
                b = beta.reshape(-1)
                if g.shape[0] != c or b.shape[0] != c:
                    raise ValueError(f"FiLM lead size mismatch: tensor leads={c}, gamma={g.shape[0]}, beta={b.shape[0]}")
                return arr * g[None, None, :] + b[None, None, :]
            if gamma.ndim == 2 and beta.ndim == 2:
                g = gamma
                b = beta
                if g.shape[0] != arr.shape[0] or b.shape[0] != arr.shape[0]:
                    raise ValueError(
                        f"FiLM batch mismatch: x batch={arr.shape[0]}, gamma batch={g.shape[0]}, beta batch={b.shape[0]}"
                    )
                if g.shape[1] != c or b.shape[1] != c:
                    raise ValueError(f"FiLM lead size mismatch: tensor leads={c}, gamma={g.shape[1]}, beta={b.shape[1]}")
                return arr * g[:, None, :] + b[:, None, :]
            raise ValueError(
                f"FiLM rank mismatch for rank-3 input: gamma={tuple(gamma.shape)} beta={tuple(beta.shape)}"
            )
        raise ValueError(f"Unsupported tensor rank for FiLM: {tuple(arr.shape)}")

    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        g_np = np.asarray(gamma, dtype=np.float32).reshape(-1)
        b_np = np.asarray(beta, dtype=np.float32).reshape(-1)
        if g_np.shape[0] < 1 or b_np.shape[0] < 1:
            raise ValueError("FiLM gamma/beta must contain at least one value for 1D input")
        g = float(g_np[0])
        b = float(b_np[0])
        return (arr * g + b).astype(np.float32)

    c = int(arr.shape[-1])
    g = np.asarray(gamma, dtype=np.float32)
    b = np.asarray(beta, dtype=np.float32)
    if arr.ndim == 2:
        if g.ndim != 1 or b.ndim != 1:
            raise ValueError(f"Rank-2 input expects rank-1 gamma/beta; got gamma={g.shape} beta={b.shape}")
        if g.shape[0] != c or b.shape[0] != c:
            raise ValueError(f"FiLM lead size mismatch: tensor leads={c}, gamma={g.shape[0]}, beta={b.shape[0]}")
        return (arr * g[None, :] + b[None, :]).astype(np.float32)
    if arr.ndim == 3:
        if g.ndim == 1 and b.ndim == 1:
            if g.shape[0] != c or b.shape[0] != c:
                raise ValueError(f"FiLM lead size mismatch: tensor leads={c}, gamma={g.shape[0]}, beta={b.shape[0]}")
            return (arr * g[None, None, :] + b[None, None, :]).astype(np.float32)
        if g.ndim == 2 and b.ndim == 2:
            if g.shape[0] != arr.shape[0] or b.shape[0] != arr.shape[0]:
                raise ValueError(f"FiLM batch mismatch: x batch={arr.shape[0]}, gamma batch={g.shape[0]}, beta batch={b.shape[0]}")
            if g.shape[1] != c or b.shape[1] != c:
                raise ValueError(f"FiLM lead size mismatch: tensor leads={c}, gamma={g.shape[1]}, beta={b.shape[1]}")
            return (arr * g[:, None, :] + b[:, None, :]).astype(np.float32)
        raise ValueError(f"FiLM rank mismatch for rank-3 input: gamma={g.shape}, beta={b.shape}")
    raise ValueError(f"Unsupported array rank for FiLM: {arr.shape}")

from __future__ import annotations

import torch


def _corrcoef_1d(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    num = torch.sum(x_centered * y_centered)
    den = torch.sqrt(torch.sum(x_centered.square()) * torch.sum(y_centered.square()) + eps)
    return num / den


def differentiable_batch_pcc(clean: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    return _corrcoef_1d(clean.reshape(-1), recon.reshape(-1))


def compute_batch_metrics(clean: torch.Tensor, recon: torch.Tensor) -> dict[str, float]:
    if clean.shape != recon.shape:
        raise ValueError(f"clean/recon shape mismatch: {tuple(clean.shape)} vs {tuple(recon.shape)}")
    mse = torch.mean((clean - recon) ** 2)
    rmse = torch.sqrt(mse + 1e-12)
    corr = differentiable_batch_pcc(clean, recon)
    prd = 100.0 * torch.linalg.norm(clean - recon) / (torch.linalg.norm(clean) + 1e-8)
    return {
        "mse": float(mse.detach().cpu()),
        "rmse": float(rmse.detach().cpu()),
        "corr": float(corr.detach().cpu()),
        "pcc": float(corr.detach().cpu()),
        "prd": float(prd.detach().cpu()),
    }

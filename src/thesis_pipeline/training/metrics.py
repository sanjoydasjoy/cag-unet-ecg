from __future__ import annotations

import torch

from thesis_pipeline.evaluation.signal_metrics import compute_signal_metrics


def _corrcoef_1d(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    num = torch.sum(x_centered * y_centered)
    den = torch.sqrt(torch.sum(x_centered.square()) * torch.sum(y_centered.square()) + eps)
    return num / den


def differentiable_batch_pcc(clean: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    return _corrcoef_1d(clean.reshape(-1), recon.reshape(-1))


def compute_batch_metrics(
    clean: torch.Tensor,
    recon: torch.Tensor,
    corrupted: torch.Tensor | None = None,
) -> dict[str, float]:
    """Backward-compatible wrapper around the evaluation signal metrics module."""
    signal = compute_signal_metrics(clean=clean, reconstructed=recon, corrupted=corrupted)
    mse = torch.mean((clean - recon) ** 2)
    return {
        "mse": float(mse.detach().cpu()),
        "rmse": float(signal["rmse"]),
        "corr": float(signal["corr"]),
        "pcc": float(signal["pcc"]),
        "prd": float(signal["prd"]),
        "mae": float(signal["mae"]),
        "snr": float(signal["snr"]),
        "snr_imp": float(signal["snr_imp"]),
    }

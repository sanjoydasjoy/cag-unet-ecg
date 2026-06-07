from __future__ import annotations

from typing import Any

import numpy as np
import torch


def _to_numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _flatten_torch(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1).to(dtype=torch.float32)


def _flatten_numpy(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _pcc_torch(clean: torch.Tensor, recon: torch.Tensor, eps: float) -> torch.Tensor:
    x = _flatten_torch(clean)
    y = _flatten_torch(recon)
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    num = torch.sum(x_centered * y_centered)
    den = torch.sqrt(torch.sum(x_centered.square()) * torch.sum(y_centered.square()) + eps)
    return num / den


def _pcc_numpy(clean: np.ndarray, recon: np.ndarray, eps: float) -> float:
    x = _flatten_numpy(clean)
    y = _flatten_numpy(recon)
    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)
    num = float(np.sum(x_centered * y_centered))
    den = float(np.sqrt(np.sum(x_centered**2) * np.sum(y_centered**2) + eps))
    return num / den


def _snr_db_numpy(clean: np.ndarray, observed: np.ndarray, eps: float) -> float:
    c = _flatten_numpy(clean)
    o = _flatten_numpy(observed)
    signal_power = float(np.mean(c**2))
    noise_power = float(np.mean((c - o) ** 2))
    return float(10.0 * np.log10((signal_power + eps) / (noise_power + eps)))


def _snr_db_torch(clean: torch.Tensor, observed: torch.Tensor, eps: float) -> torch.Tensor:
    c = _flatten_torch(clean)
    o = _flatten_torch(observed)
    signal_power = torch.mean(c.square())
    noise_power = torch.mean((c - o).square())
    return 10.0 * torch.log10((signal_power + eps) / (noise_power + eps))


def compute_signal_metrics(
    clean: torch.Tensor | np.ndarray,
    reconstructed: torch.Tensor | np.ndarray,
    corrupted: torch.Tensor | np.ndarray | None = None,
    *,
    eps: float = 1e-8,
) -> dict[str, float]:
    """
    Compute literature-standard ECG signal reconstruction metrics.

    Literature sources:
    - PCC / RMSE / MAE / PRD are standard in ECG denoising studies
      (e.g., ECGrecover, MC-MAE, FMHA-AE).
    - SNR follows the signal power to error power definition:
      SNR = 10 * log10(P_signal / P_noise).
    - SNR improvement follows restoration literature:
      SNRimp = SNR_output - SNR_input.

    Mathematical definitions:
    - pcc = corr(clean, reconstructed)
    - rmse = sqrt(mean((clean - reconstructed)^2))
    - prd = 100 * ||clean - reconstructed||_2 / ||clean||_2
    - mae = mean(abs(clean - reconstructed))
    - snr = 10 * log10(mean(clean^2) / mean((clean - reconstructed)^2))
    - snr_imp = snr_output - snr_input

    Units:
    - pcc, prd, mae, rmse are unitless in normalized-space evaluation.
    - snr and snr_imp are in dB.

    Assumptions:
    - clean and reconstructed are shape-compatible tensors/arrays.
    - If corrupted is provided, it is in the same scale as clean/reconstructed.
    """
    if clean.shape != reconstructed.shape:
        raise ValueError(f"shape mismatch clean={tuple(clean.shape)} reconstructed={tuple(reconstructed.shape)}")
    if corrupted is not None and clean.shape != corrupted.shape:
        raise ValueError(f"shape mismatch clean={tuple(clean.shape)} corrupted={tuple(corrupted.shape)}")

    if isinstance(clean, torch.Tensor) and isinstance(reconstructed, torch.Tensor):
        mse = torch.mean((clean - reconstructed) ** 2)
        rmse = torch.sqrt(mse + 1e-12)
        pcc = _pcc_torch(clean, reconstructed, eps=eps)
        mae = torch.mean(torch.abs(clean - reconstructed))
        prd = 100.0 * torch.linalg.norm(clean - reconstructed) / (torch.linalg.norm(clean) + eps)
        snr = _snr_db_torch(clean, reconstructed, eps=eps)

        if corrupted is not None and isinstance(corrupted, torch.Tensor):
            snr_in = _snr_db_torch(clean, corrupted, eps=eps)
            snr_imp = snr - snr_in
        elif corrupted is not None:
            c_np = _to_numpy(clean)
            r_np = _to_numpy(reconstructed)
            x_np = _to_numpy(corrupted)
            snr = torch.as_tensor(_snr_db_numpy(c_np, r_np, eps=eps), dtype=torch.float32)
            snr_imp = torch.as_tensor(_snr_db_numpy(c_np, r_np, eps=eps) - _snr_db_numpy(c_np, x_np, eps=eps))
        else:
            snr_imp = torch.as_tensor(float("nan"), dtype=torch.float32)

        pcc_f = float(pcc.detach().cpu())
        return {
            "pcc": pcc_f,
            "corr": pcc_f,
            "rmse": float(rmse.detach().cpu()),
            "prd": float(prd.detach().cpu()),
            "mae": float(mae.detach().cpu()),
            "snr": float(snr.detach().cpu()),
            "snr_imp": float(snr_imp.detach().cpu()),
        }

    clean_np = _to_numpy(clean)
    recon_np = _to_numpy(reconstructed)
    mse_np = float(np.mean((clean_np - recon_np) ** 2))
    rmse_np = float(np.sqrt(mse_np + 1e-12))
    pcc_np = float(_pcc_numpy(clean_np, recon_np, eps=eps))
    prd_np = float(100.0 * np.linalg.norm(clean_np.reshape(-1) - recon_np.reshape(-1)) / (np.linalg.norm(clean_np.reshape(-1)) + eps))
    mae_np = float(np.mean(np.abs(clean_np - recon_np)))
    snr_out = _snr_db_numpy(clean_np, recon_np, eps=eps)
    if corrupted is not None:
        corrupted_np = _to_numpy(corrupted)
        snr_in = _snr_db_numpy(clean_np, corrupted_np, eps=eps)
        snr_imp = float(snr_out - snr_in)
    else:
        snr_imp = float("nan")
    return {
        "pcc": pcc_np,
        "corr": pcc_np,
        "rmse": rmse_np,
        "prd": prd_np,
        "mae": mae_np,
        "snr": float(snr_out),
        "snr_imp": snr_imp,
    }

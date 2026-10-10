"""Limb-lead consistency (Einthoven / Goldberger) residuals, WORK_PLAN 6.8.

For a physically valid 12-lead ECG in mV (lead order I, II, III, aVR, aVL, aVF, V1-V6):
    III = II - I,  aVR = -(I + II)/2,  aVL = I - II/2,  aVF = II - I/2
Residuals are ~quantization level on raw PTB-XL; reconstructions that break the
relations reveal non-physical output. Report RMS residual per relation in mV.
"""

from __future__ import annotations

import numpy as np
import torch

RELATIONS: tuple[str, ...] = ("einthoven_III", "goldberger_aVR", "goldberger_aVL", "goldberger_aVF")


def lead_consistency_residuals(ecg_mv: np.ndarray | torch.Tensor) -> dict[str, float]:
    """RMS residual (mV) of each limb-lead relation for a (T, 12) or (B, T, 12) ECG, pooled over batch."""
    x = ecg_mv.detach().cpu().numpy() if isinstance(ecg_mv, torch.Tensor) else np.asarray(ecg_mv)
    x = x.astype(np.float64)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or x.shape[-1] != 12:
        raise ValueError(f"Expected (T, 12) or (B, T, 12); got {x.shape}")
    lead_i, lead_ii, lead_iii, avr, avl, avf = (x[..., k] for k in range(6))
    residuals = {
        "einthoven_III": lead_iii - (lead_ii - lead_i),
        "goldberger_aVR": avr + 0.5 * (lead_i + lead_ii),
        "goldberger_aVL": avl - (lead_i - 0.5 * lead_ii),
        "goldberger_aVF": avf - (lead_ii - 0.5 * lead_i),
    }
    out = {name: float(np.sqrt(np.mean(r**2))) for name, r in residuals.items()}
    out["mean_rms"] = float(np.mean([out[n] for n in RELATIONS]))
    return out

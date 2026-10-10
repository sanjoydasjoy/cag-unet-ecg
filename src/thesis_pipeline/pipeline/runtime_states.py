from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .tensor_contracts import Stage4Outputs, Stage5Inputs


@dataclass(frozen=True)
class PipelineRuntimeState:
    """Synthetic path. Canonical layout for ECG tensors: (T, C) = (5000, 12), optionally batched."""

    clean_ecg_tensor: np.ndarray | torch.Tensor  # clean reference after device filter (mV)
    stage2_corrupted_tensor: np.ndarray | torch.Tensor  # corrupted after device filter (mV)
    clean_ecg_normalized: np.ndarray | torch.Tensor  # clean, mapped with observed-input stats
    stage3_preprocessed_tensor: np.ndarray | torch.Tensor  # corrupted, reference-free normalized
    norm_median: np.ndarray | torch.Tensor  # per-lead offset (…, 1, C)
    norm_scale: np.ndarray | torch.Tensor  # shared scale (…, 1, 1)
    stage4_uncertainty_outputs: Stage4Outputs
    film_conditioning_tensor: dict[str, np.ndarray | torch.Tensor]
    stage5_encoder_inputs: Stage5Inputs
    stage5_latent_embeddings: np.ndarray | torch.Tensor
    reconstruction_outputs: dict[str, Any]
    stage7_loss_system: dict[str, Any]
    # Ground-truth severity targets for the reliability head: {"lead": (B,T,12), "electrode": (B,T,10),
    # "electrode_mask": (B,) bool}. Lead targets exist for every arm, electrode targets for the electrode arm only.
    reliability_gt: dict[str, Any] | None = None


@dataclass(frozen=True)
class RealInputRuntimeState:
    """Real path (no clean reference, no Stage 2, no loss)."""

    observed_ecg_tensor: torch.Tensor  # observed recording after device filter (mV)
    stage3_preprocessed_tensor: torch.Tensor
    norm_median: torch.Tensor
    norm_scale: torch.Tensor
    stage4_uncertainty_outputs: Stage4Outputs
    stage5_latent_embeddings: torch.Tensor
    reconstructed_normalized: torch.Tensor
    reconstructed_mv: torch.Tensor

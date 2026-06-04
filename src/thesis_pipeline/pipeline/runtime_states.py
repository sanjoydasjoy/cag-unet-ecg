from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .tensor_contracts import Stage4Outputs, Stage5Inputs


@dataclass(frozen=True)
class PipelineRuntimeState:
    # Canonical layout for all ECG tensors: (T, C) = (5000, 12).
    clean_ecg_tensor: np.ndarray | torch.Tensor  # RAW acquisition units
    stage2_corrupted_tensor: np.ndarray | torch.Tensor  # RAW corrupted
    clean_ecg_normalized: np.ndarray | torch.Tensor  # anchored norm (clean anchors)
    stage3_preprocessed_tensor: np.ndarray | torch.Tensor  # anchored norm (corrupted)
    norm_median: np.ndarray | torch.Tensor
    norm_scale: np.ndarray | torch.Tensor
    stage4_uncertainty_outputs: Stage4Outputs
    film_conditioning_tensor: dict[str, np.ndarray | torch.Tensor]
    stage5_encoder_inputs: Stage5Inputs
    stage5_latent_embeddings: np.ndarray | torch.Tensor
    reconstruction_outputs: dict[str, Any]
    stage7_loss_system: dict[str, Any]

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs
from models.stage4_uncertainty import Stage4MCUncertaintyEstimator

from .corruption_probability import estimate_corruption_probabilities
from .film_generator import generate_film_parameters
from .uncertainty_heads import (
    estimate_aleatoric_scores,
    estimate_epistemic_scores,
)
from .uncertainty_maps import build_uncertainty_maps


@dataclass(frozen=True)
class CorruptionUncertaintyEstimator:
    """Stage 4 uncertainty estimator producing conditioning-ready outputs."""

    mc_model: Stage4MCUncertaintyEstimator | None = None
    mc_passes: int = 5
    # Populated on-demand when MC model is active and a clean target is provided.
    last_scout_loss: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)
    last_rough_prediction: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)
    # (lead_logits, electrode_logits) from the reliability head, or None when the head is disabled.
    last_reliability_logits: tuple[torch.Tensor, torch.Tensor] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def estimate(
        self,
        stage2_corrupted: np.ndarray | torch.Tensor,
        stage3_preprocessed: np.ndarray | torch.Tensor,
        clean_ecg_normalized: np.ndarray | torch.Tensor | None = None,
    ) -> Stage4Outputs:
        # Active pipeline (training/runtime) uses stage3_preprocessed as primary input.
        # If mc_model is provided, uncertainty is epistemic via MC dropout on Stage 3 tensor.
        # Default: no supervised scout loss unless we can compute it.
        object.__setattr__(self, "last_scout_loss", None)
        object.__setattr__(self, "last_rough_prediction", None)
        object.__setattr__(self, "last_reliability_logits", None)
        reliability_lead = reliability_electrode = None

        if self.mc_model is not None:
            if not isinstance(stage3_preprocessed, torch.Tensor):
                stage3_t = torch.as_tensor(np.asarray(stage3_preprocessed, dtype=np.float32), dtype=torch.float32)
            else:
                stage3_t = stage3_preprocessed
            # Runtime layout is (B,T,C) or (T,C); normalize estimator expects rank-3.
            squeeze_back = False
            if stage3_t.ndim == 2:
                stage3_t = stage3_t.unsqueeze(0)
                squeeze_back = True
            # Use channels_last to match runtime layout (B,T,C).
            mc_out = self.mc_model(
                stage3_t,
                num_passes=int(self.mc_passes),
                layout="channels_last",
                normalize="instance_mean",
            )
            uncertainty_maps = mc_out.uncertainty_map[0] if squeeze_back else mc_out.uncertainty_map
            if mc_out.reliability_lead_logits is not None:
                lead_logits = mc_out.reliability_lead_logits[0] if squeeze_back else mc_out.reliability_lead_logits
                electrode_logits = (
                    mc_out.reliability_electrode_logits[0] if squeeze_back else mc_out.reliability_electrode_logits
                )
                object.__setattr__(self, "last_reliability_logits", (lead_logits, electrode_logits))
                reliability_lead = torch.sigmoid(lead_logits)
                reliability_electrode = torch.sigmoid(electrode_logits)

            # Optional supervised scout loss against clean_ecg_normalized (same Stage 3 normalization).
            if clean_ecg_normalized is not None:
                if not isinstance(clean_ecg_normalized, torch.Tensor):
                    clean_t = torch.as_tensor(
                        np.asarray(clean_ecg_normalized, dtype=np.float32),
                        dtype=torch.float32,
                        device=stage3_t.device,
                    )
                else:
                    clean_t = clean_ecg_normalized.to(device=stage3_t.device, dtype=torch.float32)

                if squeeze_back and clean_t.ndim == 3:
                    # Both become [T, C]
                    clean_t = clean_t[0]
                elif (not squeeze_back) and clean_t.ndim == 2:
                    # Broadcast single example across batch dim
                    clean_t = clean_t.unsqueeze(0)

                rough = mc_out.rough_prediction[0] if squeeze_back else mc_out.rough_prediction
                # Mean-squared error between scout prediction and clean normalized ECG.
                object.__setattr__(self, "last_scout_loss", torch.mean((rough - clean_t) ** 2))
                object.__setattr__(self, "last_rough_prediction", mc_out.rough_prediction)
        else:
            uncertainty_maps = build_uncertainty_maps(stage2_corrupted, stage3_preprocessed)
        corruption_probs = estimate_corruption_probabilities(uncertainty_maps)
        epistemic_scores = estimate_epistemic_scores(uncertainty_maps)
        aleatoric_scores = estimate_aleatoric_scores(uncertainty_maps)
        film_parameters = generate_film_parameters(epistemic_scores, aleatoric_scores)
        return Stage4Outputs(
            uncertainty_maps=uncertainty_maps,
            corruption_probs=corruption_probs,
            epistemic_scores=epistemic_scores,
            aleatoric_scores=aleatoric_scores,
            film_gamma=film_parameters["gamma"],
            film_beta=film_parameters["beta"],
            reliability_lead=reliability_lead,
            reliability_electrode=reliability_electrode,
        )

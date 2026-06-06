from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import torch
from torch import nn

from thesis_pipeline.pipeline.tensor_contracts import Stage5Inputs

from .latent_modulation import modulate_latent_embeddings


@dataclass(frozen=True)
class FailureAwareEncoder:
    """Stage 5 encoder interface with uncertainty-conditioned latent modulation."""

    def encode(self, stage5_inputs: Stage5Inputs) -> tuple[Stage5Inputs, np.ndarray]:
        stage3_tensor = np.asarray(stage5_inputs.ecg_tensor, dtype=np.float32)
        film_parameters = {
            "gamma": np.asarray(stage5_inputs.uncertainty_outputs.film_gamma, dtype=np.float32),
            "beta": np.asarray(stage5_inputs.uncertainty_outputs.film_beta, dtype=np.float32),
        }
        modulated = modulate_latent_embeddings(stage3_tensor, film_parameters=film_parameters)

        # Lightweight latent summary placeholder: mean over time axis.
        if modulated.ndim == 1:
            latent = np.array([float(np.mean(modulated))], dtype=np.float32)
        else:
            latent = np.mean(modulated, axis=0).astype(np.float32)

        return stage5_inputs, latent


class FailureAwareEncoderTorch(nn.Module):
    """Stage 5 torch-native CNN-Transformer hybrid with FiLM lead-wise conditioning."""

    def __init__(
        self,
        n_leads: int = 12,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        conv_kernel: int = 7,
        dropout: float = 0.1,
        model_variant: Literal["m0", "m1", "m2"] = "m2",
    ) -> None:
        super().__init__()
        self.n_leads = int(n_leads)
        self.d_model = int(d_model)
        variant = str(model_variant).lower()
        if variant not in {"m0", "m1", "m2"}:
            raise ValueError(f"Unsupported model_variant: {model_variant}")
        self.model_variant = cast(Literal["m0", "m1", "m2"], variant)
        self.encoder_input_channels = self.n_leads * 2 if self.model_variant == "m1" else self.n_leads
        padding = conv_kernel // 2
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(self.encoder_input_channels, self.d_model, kernel_size=conv_kernel, padding=padding),
            nn.GELU(),
            nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=self.d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(self.d_model)
        self.m2_uncertainty_proj = nn.Sequential(
            nn.Linear(self.n_leads, self.n_leads),
            nn.Tanh(),
        )
        self.m2_uncertainty_norm = nn.LayerNorm(self.n_leads)
        self.m2_uncertainty_gate = nn.Sequential(
            nn.Linear(self.n_leads, self.n_leads),
            nn.Sigmoid(),
        )
        self.m2_temporal_film_conv = nn.Sequential(
            nn.Conv1d(self.n_leads, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, self.d_model * 2, kernel_size=3, padding=1),
        )

    def encode(self, stage5_inputs: Stage5Inputs) -> tuple[Stage5Inputs, torch.Tensor]:
        x = stage5_inputs.ecg_tensor
        u = stage5_inputs.uncertainty_outputs.uncertainty_maps
        gamma = stage5_inputs.uncertainty_outputs.film_gamma
        beta = stage5_inputs.uncertainty_outputs.film_beta
        if (
            not isinstance(x, torch.Tensor)
            or not isinstance(u, torch.Tensor)
            or not isinstance(gamma, torch.Tensor)
            or not isinstance(beta, torch.Tensor)
        ):
            raise TypeError("FailureAwareEncoderTorch requires torch tensor contracts.")

        if self.model_variant == "m2":
            x_film = modulate_latent_embeddings(x, film_parameters={"gamma": gamma, "beta": beta})
            if not isinstance(x_film, torch.Tensor):
                raise TypeError("modulate_latent_embeddings returned non-torch output in torch path.")
            # Stronger M2 conditioning: FiLM-modulated ECG + gated uncertainty residual.
            # This preserves FiLM identity behavior while exposing richer Stage-4 context to Stage-5.
            if u.ndim == 2:
                u_batch = u.unsqueeze(0)
            elif u.ndim == 3:
                u_batch = u
            else:
                raise ValueError(f"Stage 5 expected uncertainty rank-2/3 tensor, got {tuple(u.shape)}")

            u_res = self.m2_uncertainty_proj(u_batch)
            u_res = self.m2_uncertainty_norm(u_res)

            probs = stage5_inputs.uncertainty_outputs.corruption_probs
            if not isinstance(probs, torch.Tensor):
                raise TypeError("corruption_probs must be torch tensor in torch path.")
            if probs.ndim == 1:
                probs_batch = probs.unsqueeze(0)
            elif probs.ndim == 2:
                probs_batch = probs
            else:
                raise ValueError(f"Stage 5 expected corruption_probs rank-1/2, got {tuple(probs.shape)}")

            gate = self.m2_uncertainty_gate(probs_batch).unsqueeze(1)
            if gate.shape[0] != u_res.shape[0]:
                raise ValueError(
                    f"M2 gate batch mismatch: gate={tuple(gate.shape)} uncertainty={tuple(u_res.shape)}"
                )

            x_batch = x_film.unsqueeze(0) if x_film.ndim == 2 else x_film
            x_enhanced = x_batch + gate * u_res
            x_in = x_enhanced.squeeze(0) if x_film.ndim == 2 else x_enhanced
        elif self.model_variant == "m1":
            x_in = torch.cat([x, u.detach()], dim=-1)
        else:
            _ = gamma.detach()
            _ = beta.detach()
            _ = u.detach()
            x_in = x

        if x_in.ndim == 2:
            x_batch = x_in.unsqueeze(0)
        elif x_in.ndim == 3:
            x_batch = x_in
        else:
            raise ValueError(f"Stage 5 expected rank-2/3 tensor, got {tuple(x_in.shape)}")
        if x_batch.shape[-1] != self.encoder_input_channels:
            raise ValueError(
                f"Input channel mismatch in Stage 5 encoder: expected {self.encoder_input_channels}, got {x_batch.shape[-1]}"
            )

        # Conv1d expects (B, C, T), where C is lead/channel dimension.
        feats = self.temporal_conv(x_batch.transpose(1, 2)).transpose(1, 2)
        if self.model_variant == "m2":
            if u_batch.shape[0] != feats.shape[0]:
                raise ValueError(f"M2 temporal FiLM batch mismatch: u={tuple(u_batch.shape)} feats={tuple(feats.shape)}")
            if u_batch.shape[1] != feats.shape[1]:
                raise ValueError(f"M2 temporal FiLM time mismatch: u={tuple(u_batch.shape)} feats={tuple(feats.shape)}")
            temp_out = self.m2_temporal_film_conv(u_batch.transpose(1, 2))
            gamma_t, beta_t = torch.chunk(temp_out, chunks=2, dim=1)
            feats_bct = feats.transpose(1, 2)
            if gamma_t.shape != feats_bct.shape or beta_t.shape != feats_bct.shape:
                raise ValueError(
                    f"M2 temporal FiLM shape mismatch: gamma={tuple(gamma_t.shape)} beta={tuple(beta_t.shape)} feats={tuple(feats_bct.shape)}"
                )
            feats = (feats_bct * gamma_t + beta_t).transpose(1, 2)
        latent_seq = self.norm(self.transformer(feats))
        if x_in.ndim == 2:
            latent_seq = latent_seq.squeeze(0)
        return stage5_inputs, latent_seq

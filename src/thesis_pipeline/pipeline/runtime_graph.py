from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from thesis_pipeline.encoder.adaptive_conditioning import FailureAwareEncoderTorch
from thesis_pipeline.pipeline.runtime_states import PipelineRuntimeState
from thesis_pipeline.pipeline.stage2_ops import apply_stage2
from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs, Stage5Inputs
from thesis_pipeline.pipeline.tensor_layout import assert_time_lead, to_time_lead
from thesis_pipeline.preprocess.anchored_normalize import apply_stage3_anchored
from thesis_pipeline.uncertainty.uncertainty_heads import estimate_overlap_representation
from thesis_pipeline.uncertainty.estimator import CorruptionUncertaintyEstimator
from models.stage4_uncertainty import Stage4MCUncertaintyEstimator


class MultiTaskReconstructionHead(nn.Module):
    """Stage 6 torch-native multi-task reconstruction head."""

    def __init__(self, d_model: int = 128, n_leads: int = 12) -> None:
        super().__init__()
        self.n_leads = int(n_leads)
        self.enable_prob_scaling = True
        self.denoise_head = nn.Linear(d_model, self.n_leads)
        self.missing_lead_head = nn.Linear(d_model, self.n_leads)
        self.temporal_restore_head = nn.Linear(d_model, self.n_leads)
        self.lead_correct_head = nn.Linear(d_model, self.n_leads)
        self.fusion_gate = nn.Sequential(
            nn.Linear(self.n_leads * 4, self.n_leads),
            nn.Sigmoid(),
        )

    def forward(self, stage3_tensor: torch.Tensor, latent_embeddings: torch.Tensor, stage4_outputs: Any) -> dict[str, torch.Tensor]:
        x = stage3_tensor
        z = latent_embeddings
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if z.ndim == 2:
            z = z.unsqueeze(0)
        if x.ndim != 3 or z.ndim != 3:
            raise ValueError(f"Stage6 expects rank-3 tensors, got x={tuple(x.shape)} z={tuple(z.shape)}")
        den = self.denoise_head(z)
        miss = self.missing_lead_head(z)
        temp = self.temporal_restore_head(z)
        corr = self.lead_correct_head(z)
        stacked = torch.cat([den, miss, temp, corr], dim=-1)
        gate = self.fusion_gate(stacked)
        recon = x + gate * den + (1.0 - gate) * temp

        probs_raw = stage4_outputs.corruption_probs
        if probs_raw.ndim == 1:
            probs = probs_raw.reshape(1, 1, -1)
        elif probs_raw.ndim == 2:
            probs = probs_raw[:, None, :]
        else:
            raise ValueError(f"Stage6 expected corruption_probs rank-1/2, got {tuple(probs_raw.shape)}")
        if probs.shape[0] != 1 and probs.shape[0] != recon.shape[0]:
            raise ValueError(f"Stage6 corruption_probs batch mismatch: probs={tuple(probs.shape)} recon={tuple(recon.shape)}")
        if self.enable_prob_scaling:
            recon = recon * (1.0 + probs)
        out = {
            "denoised_tensor": den.squeeze(0) if stage3_tensor.ndim == 2 else den,
            "missing_lead_tensor": miss.squeeze(0) if stage3_tensor.ndim == 2 else miss,
            "temporal_restored_tensor": temp.squeeze(0) if stage3_tensor.ndim == 2 else temp,
            "lead_corrected_tensor": corr.squeeze(0) if stage3_tensor.ndim == 2 else corr,
            "reconstructed_tensor": recon.squeeze(0) if stage3_tensor.ndim == 2 else recon,
        }
        return out


def _stage7_losses_torch(
    clean_normalized: torch.Tensor,
    reconstruction_outputs: dict[str, torch.Tensor],
    latent: torch.Tensor,
    loss_stage4_scout: torch.Tensor | None = None,
    model_variant: str = "m2",
) -> dict[str, torch.Tensor]:
    """Stage 7 losses in anchored normalized space (matches Stage 3 / Stage 6)."""
    clean = clean_normalized
    recon = reconstruction_outputs["reconstructed_tensor"]
    if clean.shape != recon.shape:
        raise ValueError(f"Stage7 clean/recon shape mismatch: {tuple(clean.shape)} vs {tuple(recon.shape)}")
    loss_reconstruction = torch.mean((clean - recon) ** 2)
    if clean.ndim == 2:
        loss_morphology = torch.mean((torch.diff(clean, dim=0) - torch.diff(recon, dim=0)) ** 2)
        lead_dim = 0
    else:
        loss_morphology = torch.mean((torch.diff(clean, dim=1) - torch.diff(recon, dim=1)) ** 2)
        lead_dim = 1
    clean_mean = torch.mean(clean, dim=lead_dim)
    recon_mean = torch.mean(recon, dim=lead_dim)
    clean_std = torch.std(clean, dim=lead_dim) + 1e-6
    recon_std = torch.std(recon, dim=lead_dim) + 1e-6
    loss_physiology = torch.mean((clean_mean - recon_mean) ** 2) + torch.mean((clean_std - recon_std) ** 2)
    loss_representation = torch.mean(latent ** 2)
    loss_task_consistency = (
        torch.mean((reconstruction_outputs["denoised_tensor"] - reconstruction_outputs["temporal_restored_tensor"]) ** 2)
        + torch.mean((reconstruction_outputs["missing_lead_tensor"] - reconstruction_outputs["lead_corrected_tensor"]) ** 2)
    )
    if loss_stage4_scout is None:
        loss_stage4_scout = torch.as_tensor(0.0, dtype=loss_reconstruction.dtype, device=loss_reconstruction.device)
    clean_flat = clean.reshape(clean.shape[0], -1) if clean.ndim == 3 else clean.reshape(1, -1)
    recon_flat = recon.reshape(recon.shape[0], -1) if recon.ndim == 3 else recon.reshape(1, -1)
    clean_centered = clean_flat - clean_flat.mean(dim=1, keepdim=True)
    recon_centered = recon_flat - recon_flat.mean(dim=1, keepdim=True)
    numerator = torch.sum(clean_centered * recon_centered, dim=1)
    denominator = torch.sqrt(torch.sum(clean_centered**2, dim=1) * torch.sum(recon_centered**2, dim=1) + 1e-8)
    pcc = torch.mean(numerator / denominator)
    loss_pcc = 1.0 - pcc
    loss_total = (
        loss_reconstruction
        + 0.25 * loss_morphology
        + 0.15 * loss_physiology
        + 0.05 * loss_representation
        + 0.10 * loss_task_consistency
        + 1.0 * loss_stage4_scout
    )
    if str(model_variant).lower() == "m2":
        loss_total = loss_total + 0.25 * loss_pcc
    return {
        "loss_reconstruction": loss_reconstruction,
        "loss_morphology": loss_morphology,
        "loss_physiology": loss_physiology,
        "loss_representation": loss_representation,
        "loss_task_consistency": loss_task_consistency,
        "loss_stage4_scout": loss_stage4_scout,
        "loss_pcc": loss_pcc,
        "loss_total": loss_total,
    }


def _run_stage2_stage3_numpy(
    clean_ecg: np.ndarray,
    *,
    fs_hz: float,
    noise_pools_dir: Path,
    mode: str,
    seed: int,
    stage2_config: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    clean_raw = np.asarray(to_time_lead(clean_ecg), dtype=np.float32)
    assert_time_lead(clean_raw, name="clean_ecg")
    corrupted_raw, latent_state = apply_stage2(
        clean_raw,
        fs_hz=fs_hz,
        noise_pools_dir=noise_pools_dir,
        mode=mode,
        seed=seed,
        stage2_config=stage2_config,
    )
    st3 = apply_stage3_anchored(clean_raw, corrupted_raw)
    return (
        clean_raw,
        corrupted_raw,
        np.asarray(st3["clean_ecg_normalized"], dtype=np.float32),
        np.asarray(st3["stage3_preprocessed"], dtype=np.float32),
        np.asarray(st3["norm_median"], dtype=np.float32),
        np.asarray(st3["norm_scale"], dtype=np.float32),
        latent_state,
    )


@dataclass
class FailureAwarePhysioPipelineTorch:
    fs_hz: float
    noise_pools_dir: Path
    device: torch.device
    n_leads: int = 12
    encoder_d_model: int = 128
    model_variant: str = "m2"
    ablate_uncertainty_maps_zero: bool = False
    ablate_film_identity: bool = False
    ablate_stage6_prob_scaling_off: bool = False

    def __post_init__(self) -> None:
        self.encoder = FailureAwareEncoderTorch(
            n_leads=self.n_leads,
            d_model=self.encoder_d_model,
            model_variant=self.model_variant,
        ).to(self.device)
        self.stage4_model = Stage4MCUncertaintyEstimator(n_leads=self.n_leads).to(self.device)
        self.stage4_estimator = CorruptionUncertaintyEstimator(mc_model=self.stage4_model, mc_passes=5)

    def _stage2_stage3(
        self,
        clean: torch.Tensor,
        mode: str,
        seed: int,
        stage2_config: dict[str, Any] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if clean.ndim == 2:
            clean_raw, s2, clean_norm, s3, med, scl, _ = _run_stage2_stage3_numpy(
                clean.detach().cpu().numpy(),
                fs_hz=self.fs_hz,
                noise_pools_dir=self.noise_pools_dir,
                mode=mode,
                seed=seed,
                stage2_config=stage2_config,
            )
            return (
                torch.as_tensor(clean_raw, dtype=clean.dtype, device=self.device),
                torch.as_tensor(s2, dtype=clean.dtype, device=self.device),
                torch.as_tensor(clean_norm, dtype=clean.dtype, device=self.device),
                torch.as_tensor(s3, dtype=clean.dtype, device=self.device),
                torch.as_tensor(med, dtype=clean.dtype, device=self.device),
                torch.as_tensor(scl, dtype=clean.dtype, device=self.device),
            )
        if clean.ndim == 3:
            clean_raw_l: list[np.ndarray] = []
            s2_l: list[np.ndarray] = []
            cn_l: list[np.ndarray] = []
            s3_l: list[np.ndarray] = []
            med_l: list[np.ndarray] = []
            scl_l: list[np.ndarray] = []
            for i in range(int(clean.shape[0])):
                c_raw, s2, cn, s3, med, scl, _ = _run_stage2_stage3_numpy(
                    clean[i].detach().cpu().numpy(),
                    fs_hz=self.fs_hz,
                    noise_pools_dir=self.noise_pools_dir,
                    mode=mode,
                    seed=seed + i,
                    stage2_config=stage2_config,
                )
                clean_raw_l.append(c_raw)
                s2_l.append(s2)
                cn_l.append(cn)
                s3_l.append(s3)
                med_l.append(med)
                scl_l.append(scl)
            return (
                torch.as_tensor(np.stack(clean_raw_l), dtype=clean.dtype, device=self.device),
                torch.as_tensor(np.stack(s2_l), dtype=clean.dtype, device=self.device),
                torch.as_tensor(np.stack(cn_l), dtype=clean.dtype, device=self.device),
                torch.as_tensor(np.stack(s3_l), dtype=clean.dtype, device=self.device),
                torch.as_tensor(np.stack(med_l), dtype=clean.dtype, device=self.device),
                torch.as_tensor(np.stack(scl_l), dtype=clean.dtype, device=self.device),
            )
        raise ValueError(f"Torch runtime expects clean tensor rank-2/3, got {tuple(clean.shape)}")

    def run_with_model(
        self,
        clean_ecg: torch.Tensor,
        stage6_model: nn.Module,
        mode: str = "baseline",
        seed: int = 0,
        stage2_config: dict[str, Any] | None = None,
        enforce_contracts: bool = True,
    ) -> PipelineRuntimeState:
        clean = clean_ecg.to(device=self.device, dtype=torch.float32)

        (
            clean_raw,
            stage2_corrupted_tensor,
            clean_ecg_normalized,
            stage3_preprocessed_tensor,
            norm_median,
            norm_scale,
        ) = self._stage2_stage3(
            clean=clean,
            mode=mode,
            seed=seed,
            stage2_config=stage2_config,
        )

        stage4_uncertainty_outputs = self.stage4_estimator.estimate(
            stage2_corrupted_tensor,
            stage3_preprocessed_tensor,
            clean_ecg_normalized,
        )

        if self.ablate_uncertainty_maps_zero or self.ablate_film_identity:
            u = stage4_uncertainty_outputs.uncertainty_maps
            g = stage4_uncertainty_outputs.film_gamma
            b = stage4_uncertainty_outputs.film_beta
            if isinstance(u, torch.Tensor):
                u_eff = torch.zeros_like(u) if self.ablate_uncertainty_maps_zero else u
                g_eff = torch.ones_like(g) if self.ablate_film_identity else g
                b_eff = torch.zeros_like(b) if self.ablate_film_identity else b
            else:
                u_eff = np.zeros_like(u) if self.ablate_uncertainty_maps_zero else u
                g_eff = np.ones_like(g) if self.ablate_film_identity else g
                b_eff = np.zeros_like(b) if self.ablate_film_identity else b
            stage4_uncertainty_outputs = Stage4Outputs(
                uncertainty_maps=u_eff,
                corruption_probs=stage4_uncertainty_outputs.corruption_probs,
                epistemic_scores=stage4_uncertainty_outputs.epistemic_scores,
                aleatoric_scores=stage4_uncertainty_outputs.aleatoric_scores,
                film_gamma=g_eff,
                film_beta=b_eff,
            )

        overlap_representation = estimate_overlap_representation(stage4_uncertainty_outputs.corruption_probs)
        film_conditioning_tensor = {
            "gamma": stage4_uncertainty_outputs.film_gamma,
            "beta": stage4_uncertainty_outputs.film_beta,
        }

        stage5_contract_inputs = Stage5Inputs(
            ecg_tensor=stage3_preprocessed_tensor,
            uncertainty_outputs=stage4_uncertainty_outputs,
        )
        stage5_encoder_inputs, stage5_latent_embeddings = self.encoder.encode(stage5_contract_inputs)

        prev_prob_scaling = None
        disable_prob_scaling = self.ablate_stage6_prob_scaling_off or str(self.model_variant).lower() == "m2"
        if disable_prob_scaling and isinstance(stage6_model, MultiTaskReconstructionHead):
            prev_prob_scaling = bool(stage6_model.enable_prob_scaling)
            stage6_model.enable_prob_scaling = False
        try:
            reconstruction_outputs = stage6_model(
                stage3_tensor=stage3_preprocessed_tensor,
                latent_embeddings=stage5_latent_embeddings,
                stage4_outputs=stage4_uncertainty_outputs,
            )
        finally:
            if prev_prob_scaling is not None and isinstance(stage6_model, MultiTaskReconstructionHead):
                stage6_model.enable_prob_scaling = prev_prob_scaling
        if "reconstructed_tensor" not in reconstruction_outputs:
            raise ValueError("Stage6 model must output key 'reconstructed_tensor'.")

        if enforce_contracts and not bool(torch.isfinite(reconstruction_outputs["reconstructed_tensor"]).all().item()):
            raise ValueError("Pre-loss contract violation: reconstructed_tensor contains non-finite values.")
        stage7_loss_system = _stage7_losses_torch(
            clean_ecg_normalized,
            reconstruction_outputs,
            stage5_latent_embeddings,
            self.stage4_estimator.last_scout_loss,
            model_variant=self.model_variant,
        )
        if enforce_contracts and not bool(torch.isfinite(stage7_loss_system["loss_total"]).item()):
            raise ValueError("Pre-optimizer contract violation: loss_total is non-finite.")

        return PipelineRuntimeState(
            clean_ecg_tensor=clean_raw,
            stage2_corrupted_tensor=stage2_corrupted_tensor,
            clean_ecg_normalized=clean_ecg_normalized,
            stage3_preprocessed_tensor=stage3_preprocessed_tensor,
            norm_median=norm_median,
            norm_scale=norm_scale,
            stage4_uncertainty_outputs=stage4_uncertainty_outputs,
            film_conditioning_tensor=film_conditioning_tensor,
            stage5_encoder_inputs=stage5_encoder_inputs,
            stage5_latent_embeddings=stage5_latent_embeddings,
            reconstruction_outputs={
                **reconstruction_outputs,
                "overlap_representation": overlap_representation,
            },
            stage7_loss_system=stage7_loss_system,
        )


@dataclass(frozen=True)
class FailureAwarePhysioPipeline:
    """CPU-friendly wrapper; executes the same Stages 2–7 path as FailureAwarePhysioPipelineTorch."""

    fs_hz: float
    noise_pools_dir: Path
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    stage6_model: nn.Module | None = None
    model_variant: str = "m2"
    ablate_uncertainty_maps_zero: bool = False
    ablate_film_identity: bool = False
    ablate_stage6_prob_scaling_off: bool = False

    def run(
        self,
        clean_ecg: np.ndarray,
        mode: str = "baseline",
        seed: int = 0,
        stage2_config: dict[str, Any] | None = None,
        stage4_method: str = "mc_dropout_proxy",
    ) -> PipelineRuntimeState:
        _ = stage4_method
        clean_arr = np.asarray(to_time_lead(clean_ecg), dtype=np.float32)
        assert_time_lead(clean_arr, name="clean_ecg")
        torch_runtime = FailureAwarePhysioPipelineTorch(
            fs_hz=self.fs_hz,
            noise_pools_dir=self.noise_pools_dir,
            device=self.device,
            model_variant=self.model_variant,
            ablate_uncertainty_maps_zero=bool(self.ablate_uncertainty_maps_zero),
            ablate_film_identity=bool(self.ablate_film_identity),
            ablate_stage6_prob_scaling_off=bool(self.ablate_stage6_prob_scaling_off),
        )
        stage6 = self.stage6_model if self.stage6_model is not None else MultiTaskReconstructionHead()
        stage6 = stage6.to(self.device)
        stage6.eval()
        torch_runtime.encoder.eval()
        with torch.no_grad():
            clean_t = torch.as_tensor(clean_arr, dtype=torch.float32, device=self.device)
            return torch_runtime.run_with_model(
                clean_ecg=clean_t,
                stage6_model=stage6,
                mode=mode,
                seed=seed,
                stage2_config=stage2_config,
                enforce_contracts=True,
            )

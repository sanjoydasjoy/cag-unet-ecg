from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.stage4_uncertainty import Stage4MCUncertaintyEstimator
from thesis_pipeline.corruption_electrode.severity import (
    SEVERITY_REF_FLOOR_MV,
    SEVERITY_WINDOW_S,
    reference_amplitude,
    severity_map,
)
from thesis_pipeline.encoder.adaptive_conditioning import FailureAwareEncoderTorch
from thesis_pipeline.pipeline.runtime_settings import LossWeights, RuntimeSettings
from thesis_pipeline.pipeline.runtime_states import PipelineRuntimeState, RealInputRuntimeState
from thesis_pipeline.pipeline.stage2_ops import apply_stage2
from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs, Stage5Inputs
from thesis_pipeline.pipeline.tensor_layout import assert_time_lead, to_time_lead
from thesis_pipeline.preprocess.device_filter import apply_device_filter
from thesis_pipeline.preprocess.robust_normalize import apply_stage3_reference_free
from thesis_pipeline.training.metrics import differentiable_batch_pcc
from thesis_pipeline.uncertainty.estimator import CorruptionUncertaintyEstimator
from thesis_pipeline.uncertainty.uncertainty_heads import estimate_overlap_representation


class ArtifactAwareReconstructionHead(nn.Module):
    """Stage 6: artifact-aware reconstruction (one definition for every variant).

        corrected  = x + correction(z)            residual correction of the observed lead
        completed  = completion(z)                estimate rebuilt from the shared, cross-lead latent
        w          = sigmoid(weight(z) [+ s * logit(R)])
        x_hat      = (1 - w) * corrected + w * completed

    ``w`` is the per-lead, per-sample weight on completion. It starts at ~0.05 (weight head zero-initialised, bias
    -3), so training begins as a plain residual denoiser. With ``reliability_prior`` (M1/M2 with the reliability head),
    the Stage 4 reliability R (predicted corruption severity, detached) shifts ``w`` towards completion where the input
    lead is unreliable. Replaces the thesis head, whose four linear "multi-task" heads had no task-specific supervision.
    """

    def __init__(self, d_model: int = 128, n_leads: int = 12, reliability_prior: bool = False) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_leads = int(n_leads)
        self.reliability_prior = bool(reliability_prior)
        self.correction_head = nn.Linear(self.d_model, self.n_leads)
        self.completion_head = nn.Linear(self.d_model, self.n_leads)
        self.weight_head = nn.Linear(self.d_model, self.n_leads)
        nn.init.zeros_(self.weight_head.weight)
        nn.init.constant_(self.weight_head.bias, -3.0)
        if self.reliability_prior:
            self.prior_scale = nn.Parameter(torch.ones(self.n_leads))

    def forward(self, stage3_tensor: torch.Tensor, latent_embeddings: torch.Tensor, stage4_outputs: Any) -> dict[str, torch.Tensor]:
        squeeze = stage3_tensor.ndim == 2
        x = stage3_tensor.unsqueeze(0) if squeeze else stage3_tensor
        z = latent_embeddings.unsqueeze(0) if latent_embeddings.ndim == 2 else latent_embeddings
        if x.ndim != 3 or z.ndim != 3:
            raise ValueError(f"Stage6 expects rank-3 tensors, got x={tuple(x.shape)} z={tuple(z.shape)}")
        corrected = x + self.correction_head(z)
        completed = self.completion_head(z)
        logit = self.weight_head(z)
        if self.reliability_prior:
            r = getattr(stage4_outputs, "reliability_lead", None)
            if not isinstance(r, torch.Tensor):
                raise ValueError("reliability_prior=True requires Stage 4 reliability_lead (enable the reliability head).")
            # float32 on purpose: in fp16 (AMP) 1 - 1e-4 rounds to 1.0, so log(r / (1 - r)) becomes inf and
            # poisons the gradient (this skipped ~5% of optimizer steps on Kaggle).
            r = (r.unsqueeze(0) if r.ndim == 2 else r).detach().float().clamp(1e-4, 1.0 - 1e-4)
            logit = logit.float() + self.prior_scale * torch.log(r / (1.0 - r))
        weight = torch.sigmoid(logit)
        recon = (1.0 - weight) * corrected + weight * completed
        out = {
            "reconstructed_tensor": recon,
            "corrected_tensor": corrected,
            "completed_tensor": completed,
            "completion_weight": weight,
        }
        return {k: v.squeeze(0) for k, v in out.items()} if squeeze else out


def build_reconstruction_head(settings: RuntimeSettings, model_variant: str) -> ArtifactAwareReconstructionHead:
    """Stage 6 head matching the runtime settings. M0 never uses reliability inside the model (ablation rung R1)."""
    return ArtifactAwareReconstructionHead(
        d_model=settings.d_model,
        reliability_prior=bool(settings.reliability_head) and str(model_variant).lower() != "m0",
    )


def _stage7_losses_torch(
    clean_normalized: torch.Tensor,
    reconstruction_outputs: dict[str, torch.Tensor],
    latent: torch.Tensor,
    loss_stage4_scout: torch.Tensor | None,
    weights: LossWeights,
    reliability_logits: tuple[torch.Tensor, torch.Tensor] | None = None,
    reliability_gt: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Stage 7 losses in Stage 3 normalized space; one definition for every variant."""
    clean = clean_normalized
    recon = reconstruction_outputs["reconstructed_tensor"]
    if clean.shape != recon.shape:
        raise ValueError(f"Stage7 clean/recon shape mismatch: {tuple(clean.shape)} vs {tuple(recon.shape)}")
    zero = torch.zeros((), dtype=recon.dtype, device=recon.device)
    loss_reconstruction = torch.mean((clean - recon) ** 2)
    time_dim = 0 if clean.ndim == 2 else 1
    loss_morphology = torch.mean((torch.diff(clean, dim=time_dim) - torch.diff(recon, dim=time_dim)) ** 2)
    clean_std = torch.std(clean, dim=time_dim) + 1e-6
    recon_std = torch.std(recon, dim=time_dim) + 1e-6
    loss_physiology = torch.mean((torch.mean(clean, dim=time_dim) - torch.mean(recon, dim=time_dim)) ** 2) + torch.mean(
        (clean_std - recon_std) ** 2
    )
    loss_representation = torch.mean(latent**2)
    loss_stage4_scout = zero if loss_stage4_scout is None else loss_stage4_scout
    loss_pcc = 1.0 - differentiable_batch_pcc(clean, recon)
    loss_rel_lead = zero
    loss_rel_electrode = zero
    if reliability_logits is not None:
        if reliability_gt is None:
            raise ValueError("Reliability head is enabled but no ground-truth severity targets were provided.")
        lead_logits, electrode_logits = reliability_logits
        loss_rel_lead = F.binary_cross_entropy_with_logits(lead_logits, reliability_gt["lead"])
        mask = reliability_gt["electrode_mask"]
        if lead_logits.ndim == 2:  # unbatched (T, C)
            mask = mask.reshape(1)
        if bool(mask.any().item()):
            target = reliability_gt["electrode"]
            if electrode_logits.ndim == 2:
                electrode_logits, target = electrode_logits[None], target[None]
            loss_rel_electrode = F.binary_cross_entropy_with_logits(electrode_logits[mask], target[mask])
        else:
            loss_rel_electrode = electrode_logits.sum() * 0.0
    w = weights
    loss_total = (
        w.reconstruction * loss_reconstruction
        + w.morphology * loss_morphology
        + w.physiology * loss_physiology
        + w.representation * loss_representation
        + w.stage4_scout * loss_stage4_scout
        + w.pcc * loss_pcc
        + w.reliability_lead * loss_rel_lead
        + w.reliability_electrode * loss_rel_electrode
    )
    return {
        "loss_reconstruction": loss_reconstruction,
        "loss_morphology": loss_morphology,
        "loss_physiology": loss_physiology,
        "loss_representation": loss_representation,
        "loss_stage4_scout": loss_stage4_scout,
        "loss_pcc": loss_pcc,
        "loss_reliability_lead": loss_rel_lead,
        "loss_reliability_electrode": loss_rel_electrode,
        "loss_total": loss_total,
    }


def _run_stage2_stage3_numpy(
    clean_ecg: np.ndarray,
    *,
    fs_hz: float,
    noise_pools_dir: Path,
    mode: str,
    seed: int,
    noise_split: str,
    stage2_config: dict[str, Any] | None,
    settings: RuntimeSettings,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Synthetic path: corrupt raw clean, device-filter both, normalize with observed-only stats.

    Returns (clean_mV, corrupted_mV, clean_norm, corrupted_norm, offset, scale, gt); clean_mV and corrupted_mV are
    after the device filter. ``gt`` holds the reliability targets: lead severity (T,12) computed from the filtered
    input minus target for every arm, and electrode severity (T,10) plus a flag where the arm provides it.
    """
    clean_raw = np.asarray(to_time_lead(clean_ecg), dtype=np.float32)
    assert_time_lead(clean_raw, name="clean_ecg")
    corrupted_raw, stage2_state = apply_stage2(
        clean_raw,
        fs_hz=fs_hz,
        noise_pools_dir=noise_pools_dir,
        mode=mode,
        seed=seed,
        noise_split=noise_split,
        stage2_config=stage2_config,
    )
    clean_f = apply_device_filter(clean_raw, fs_hz, settings.device_filter)
    corrupted_f = apply_device_filter(corrupted_raw, fs_hz, settings.device_filter)
    st3 = apply_stage3_reference_free(corrupted_f, clean=clean_f, scale_floor=settings.scale_floor_mv)
    window = max(1, int(SEVERITY_WINDOW_S * fs_hz))
    lead_gt = severity_map(
        corrupted_f.astype(np.float64) - clean_f, reference_amplitude(clean_f, SEVERITY_REF_FLOOR_MV), window
    )
    electrode_gt = stage2_state.get("electrode_severity") if isinstance(stage2_state, dict) else None
    gt = {
        "lead": lead_gt.astype(np.float32),
        "electrode": (
            np.zeros((clean_f.shape[0], 10), np.float32) if electrode_gt is None else np.asarray(electrode_gt, np.float32)
        ),
        "electrode_available": np.asarray(electrode_gt is not None),
    }
    return (
        clean_f,
        corrupted_f,
        np.asarray(st3["clean_ecg_normalized"], dtype=np.float32),
        np.asarray(st3["stage3_preprocessed"], dtype=np.float32),
        np.asarray(st3["norm_median"], dtype=np.float32),
        np.asarray(st3["norm_scale"], dtype=np.float32),
        gt,
    )


def _run_real_stage3_numpy(
    observed_ecg: np.ndarray,
    *,
    fs_hz: float,
    settings: RuntimeSettings,
    apply_filter: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Real path: no Stage 2, no clean reference. Returns (observed_mV, observed_norm, offset, scale)."""
    observed = np.asarray(to_time_lead(observed_ecg), dtype=np.float32)
    assert_time_lead(observed, name="observed_ecg")
    observed_f = apply_device_filter(observed, fs_hz, settings.device_filter) if apply_filter else observed
    st3 = apply_stage3_reference_free(observed_f, clean=None, scale_floor=settings.scale_floor_mv)
    return (
        observed_f,
        np.asarray(st3["stage3_preprocessed"], dtype=np.float32),
        np.asarray(st3["norm_median"], dtype=np.float32),
        np.asarray(st3["norm_scale"], dtype=np.float32),
    )


@dataclass
class FailureAwarePhysioPipelineTorch:
    fs_hz: float
    noise_pools_dir: Path
    device: torch.device
    n_leads: int = 12
    model_variant: str = "m2"
    ablate_uncertainty_maps_zero: bool = False
    ablate_film_identity: bool = False
    settings: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
        self.encoder = FailureAwareEncoderTorch(
            n_leads=self.n_leads,
            d_model=self.settings.d_model,
            model_variant=self.model_variant,
            reliability_conditioning=self.settings.reliability_head,
            backbone=self.settings.backbone,
        ).to(self.device)
        # "FiLM off" ablation: the learned temporal FiLM becomes the identity.
        self.encoder.film_enabled = not bool(self.ablate_film_identity)
        self.stage4_model = Stage4MCUncertaintyEstimator(
            n_leads=self.n_leads,
            dropout_p=self.settings.stage4_dropout_p,
            reliability_head=self.settings.reliability_head,
            dilations=tuple(self.settings.stage4_dilations),
        ).to(self.device)
        self.stage4_estimator = CorruptionUncertaintyEstimator(
            mc_model=self.stage4_model,
            mc_passes=self.settings.mc_passes,
        )

    def _to_device(self, arrays: list[np.ndarray], dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(np.stack(arrays), dtype=dtype, device=self.device)

    def prepared_to_device(self, prepared: tuple) -> tuple:
        """Move a batch prepared in DataLoader workers (data_loading.PreparedTrainDataset) to the device.

        Returns the same 7-tuple as ``_stage2_stage3(..., return_gt=True)``.
        """
        *arrays, gt = prepared
        tensors = [torch.as_tensor(a).to(device=self.device, dtype=torch.float32) for a in arrays]
        gt_dev = {
            "lead": gt["lead"].to(device=self.device, dtype=torch.float32),
            "electrode": gt["electrode"].to(device=self.device, dtype=torch.float32),
            "electrode_mask": gt["electrode_mask"].to(device=self.device),
        }
        return (*tensors, gt_dev)

    def _stage2_stage3(
        self,
        clean: torch.Tensor,
        mode: str,
        seed: int | Sequence[int],
        stage2_config: dict[str, Any] | None,
        *,
        noise_split: str,
        return_gt: bool = False,
    ):
        """Synthetic Stage 2 + filter + Stage 3 for a (T, C) or (B, T, C) clean tensor.

        ``seed`` is either one int (sample i uses ``seed + i``) or one seed per sample. Returns 6 tensors
        (clean_mV, corrupted_mV, clean_norm, stage3, offset, scale); with ``return_gt`` also the reliability
        targets {"lead", "electrode", "electrode_mask"}.
        """
        if clean.ndim not in (2, 3):
            raise ValueError(f"Torch runtime expects clean tensor rank-2/3, got {tuple(clean.shape)}")
        batch = clean.unsqueeze(0) if clean.ndim == 2 else clean
        n = int(batch.shape[0])
        if isinstance(seed, (int, np.integer)):
            seeds = [int(seed) + i for i in range(n)]
        else:
            seeds = [int(s) for s in seed]
            if len(seeds) != n:
                raise ValueError(f"Got {len(seeds)} seeds for a batch of {n} samples")
        outs: list[list[np.ndarray]] = [[] for _ in range(6)]
        gts: list[dict[str, np.ndarray]] = []
        for i in range(n):
            result = _run_stage2_stage3_numpy(
                batch[i].detach().cpu().numpy(),
                fs_hz=self.fs_hz,
                noise_pools_dir=self.noise_pools_dir,
                mode=mode,
                seed=seeds[i],
                noise_split=noise_split,
                stage2_config=stage2_config,
                settings=self.settings,
            )
            for k in range(6):
                outs[k].append(result[k])
            gts.append(result[6])
        tensors = [self._to_device(o, clean.dtype) for o in outs]
        if clean.ndim == 2:
            tensors = [t[0] for t in tensors]
        if not return_gt:
            return tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5]
        gt = {
            "lead": self._to_device([g["lead"] for g in gts], torch.float32),
            "electrode": self._to_device([g["electrode"] for g in gts], torch.float32),
            "electrode_mask": torch.as_tensor([bool(g["electrode_available"]) for g in gts], device=self.device),
        }
        if clean.ndim == 2:
            gt = {"lead": gt["lead"][0], "electrode": gt["electrode"][0], "electrode_mask": gt["electrode_mask"][0]}
        return (*tensors, gt)

    def prepare_real_input(
        self,
        observed: torch.Tensor,
        *,
        apply_filter: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Real-input Stage 3 for a (T, C) or (B, T, C) recording: (observed_mV, stage3, offset, scale)."""
        if observed.ndim not in (2, 3):
            raise ValueError(f"Real input must be rank-2/3, got {tuple(observed.shape)}")
        batch = observed.unsqueeze(0) if observed.ndim == 2 else observed
        outs: list[list[np.ndarray]] = [[] for _ in range(4)]
        for i in range(int(batch.shape[0])):
            result = _run_real_stage3_numpy(
                batch[i].detach().cpu().numpy(),
                fs_hz=self.fs_hz,
                settings=self.settings,
                apply_filter=apply_filter,
            )
            for k in range(4):
                outs[k].append(result[k])
        tensors = [self._to_device(o, torch.float32) for o in outs]
        if observed.ndim == 2:
            tensors = [t[0] for t in tensors]
        return tensors[0], tensors[1], tensors[2], tensors[3]

    def _apply_stage4_ablations(self, outputs: Stage4Outputs) -> Stage4Outputs:
        """Conditioning-off ablation: the model sees zero uncertainty and zero reliability (heads still run)."""
        if not self.ablate_uncertainty_maps_zero:
            return outputs
        return Stage4Outputs(
            uncertainty_maps=torch.zeros_like(outputs.uncertainty_maps),
            corruption_probs=outputs.corruption_probs,
            epistemic_scores=outputs.epistemic_scores,
            aleatoric_scores=outputs.aleatoric_scores,
            film_gamma=outputs.film_gamma,
            film_beta=outputs.film_beta,
            reliability_lead=None if outputs.reliability_lead is None else torch.zeros_like(outputs.reliability_lead),
            reliability_electrode=outputs.reliability_electrode,
        )

    def _stages_4_to_6(
        self,
        stage3: torch.Tensor,
        stage6_model: nn.Module,
        clean_norm_for_scout: torch.Tensor | None,
    ) -> tuple[Stage4Outputs, Stage5Inputs, torch.Tensor, dict[str, torch.Tensor]]:
        stage4_outputs = self.stage4_estimator.estimate(stage3, stage3, clean_norm_for_scout)
        stage4_outputs = self._apply_stage4_ablations(stage4_outputs)
        stage5_inputs = Stage5Inputs(ecg_tensor=stage3, uncertainty_outputs=stage4_outputs)
        stage5_inputs, latent = self.encoder.encode(stage5_inputs)
        recon_outputs = stage6_model(stage3_tensor=stage3, latent_embeddings=latent, stage4_outputs=stage4_outputs)
        if "reconstructed_tensor" not in recon_outputs:
            raise ValueError("Stage6 model must output key 'reconstructed_tensor'.")
        return stage4_outputs, stage5_inputs, latent, recon_outputs

    def run_with_model(
        self,
        clean_ecg: torch.Tensor,
        stage6_model: nn.Module,
        mode: str = "baseline",
        seed: int | Sequence[int] = 0,
        stage2_config: dict[str, Any] | None = None,
        enforce_contracts: bool = True,
        *,
        noise_split: str,
        prepared: tuple | None = None,
    ) -> PipelineRuntimeState:
        """Synthetic path (training / synthetic evaluation): needs the clean reference.

        ``prepared``: the batch's Stage 2/3 already computed in DataLoader workers (identical values).
        """
        if prepared is not None:
            clean_mv, corrupted_mv, clean_norm, stage3, norm_median, norm_scale, reliability_gt = self.prepared_to_device(prepared)
        else:
            clean = clean_ecg.to(device=self.device, dtype=torch.float32)
            clean_mv, corrupted_mv, clean_norm, stage3, norm_median, norm_scale, reliability_gt = self._stage2_stage3(
                clean=clean,
                mode=mode,
                seed=seed,
                stage2_config=stage2_config,
                noise_split=noise_split,
                return_gt=True,
            )
        stage4_outputs, stage5_inputs, latent, recon_outputs = self._stages_4_to_6(stage3, stage6_model, clean_norm)

        if enforce_contracts and not bool(torch.isfinite(recon_outputs["reconstructed_tensor"]).all().item()):
            raise ValueError("Pre-loss contract violation: reconstructed_tensor contains non-finite values.")
        losses = _stage7_losses_torch(
            clean_norm,
            recon_outputs,
            latent,
            self.stage4_estimator.last_scout_loss,
            self.settings.loss_weights,
            reliability_logits=self.stage4_estimator.last_reliability_logits,
            reliability_gt=reliability_gt if self.settings.reliability_head else None,
        )
        if enforce_contracts and not bool(torch.isfinite(losses["loss_total"]).item()):
            raise ValueError("Pre-optimizer contract violation: loss_total is non-finite.")

        return PipelineRuntimeState(
            clean_ecg_tensor=clean_mv,
            stage2_corrupted_tensor=corrupted_mv,
            clean_ecg_normalized=clean_norm,
            stage3_preprocessed_tensor=stage3,
            norm_median=norm_median,
            norm_scale=norm_scale,
            stage4_uncertainty_outputs=stage4_outputs,
            film_conditioning_tensor={"gamma": stage4_outputs.film_gamma, "beta": stage4_outputs.film_beta},
            stage5_encoder_inputs=stage5_inputs,
            stage5_latent_embeddings=latent,
            reconstruction_outputs={
                **recon_outputs,
                "overlap_representation": estimate_overlap_representation(stage4_outputs.corruption_probs),
            },
            stage7_loss_system=losses,
            reliability_gt=reliability_gt,
        )

    def run_real_with_model(
        self,
        observed_ecg: torch.Tensor,
        stage6_model: nn.Module,
        *,
        apply_filter: bool = True,
    ) -> RealInputRuntimeState:
        """Real path (deployment / real-noise evaluation): no Stage 2, no clean reference, no loss."""
        observed = observed_ecg.to(device=self.device, dtype=torch.float32)
        observed_mv, stage3, norm_median, norm_scale = self.prepare_real_input(observed, apply_filter=apply_filter)
        stage4_outputs, _stage5_inputs, latent, recon_outputs = self._stages_4_to_6(stage3, stage6_model, None)
        recon_norm = recon_outputs["reconstructed_tensor"]
        if not bool(torch.isfinite(recon_norm).all().item()):
            raise ValueError("Real-input reconstruction contains non-finite values.")
        return RealInputRuntimeState(
            observed_ecg_tensor=observed_mv,
            stage3_preprocessed_tensor=stage3,
            norm_median=norm_median,
            norm_scale=norm_scale,
            stage4_uncertainty_outputs=stage4_outputs,
            stage5_latent_embeddings=latent,
            reconstructed_normalized=recon_norm,
            reconstructed_mv=recon_norm * norm_scale + norm_median,
        )


@dataclass(frozen=True)
class FailureAwarePhysioPipeline:
    """CPU-friendly wrapper; executes the same synthetic Stages 2–7 path as FailureAwarePhysioPipelineTorch."""

    fs_hz: float
    noise_pools_dir: Path
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    stage6_model: nn.Module | None = None
    model_variant: str = "m2"
    ablate_uncertainty_maps_zero: bool = False
    ablate_film_identity: bool = False
    settings: RuntimeSettings = field(default_factory=RuntimeSettings)

    def run(
        self,
        clean_ecg: np.ndarray,
        mode: str = "baseline",
        seed: int = 0,
        stage2_config: dict[str, Any] | None = None,
        *,
        noise_split: str,
    ) -> PipelineRuntimeState:
        clean_arr = np.asarray(to_time_lead(clean_ecg), dtype=np.float32)
        assert_time_lead(clean_arr, name="clean_ecg")
        torch_runtime = FailureAwarePhysioPipelineTorch(
            fs_hz=self.fs_hz,
            noise_pools_dir=self.noise_pools_dir,
            device=self.device,
            model_variant=self.model_variant,
            ablate_uncertainty_maps_zero=bool(self.ablate_uncertainty_maps_zero),
            ablate_film_identity=bool(self.ablate_film_identity),
            settings=self.settings,
        )
        stage6 = (
            self.stage6_model
            if self.stage6_model is not None
            else build_reconstruction_head(self.settings, self.model_variant)
        )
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
                noise_split=noise_split,
            )

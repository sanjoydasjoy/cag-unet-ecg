from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any

import torch

from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings
from thesis_pipeline.training.autocast_utils import build_grad_scaler
from thesis_pipeline.training.device import resolve_device, resolve_dtype
from thesis_pipeline.utils.epoch_logger import print_epoch_summary


def batch_seed(batch: dict[str, Any]) -> int | list[int]:
    """Per-record corruption seeds when the batch carries them, else the legacy batch seed."""
    if "sample_seeds" in batch:
        return [int(s) for s in batch["sample_seeds"]]
    return int(batch.get("seed", 0))


@dataclass
class Stage2ToStage7Trainer:
    model: torch.nn.Module
    runtime_graph: FailureAwarePhysioPipelineTorch
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler | None
    device: torch.device
    amp_enabled: bool
    scaler: torch.amp.GradScaler

    @classmethod
    def build(
        cls,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        fs_hz: float,
        noise_pools_dir: Path,
        device: str | None = None,
        amp_enabled: bool = False,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        scheduler_step_size: int = 1,
        scheduler_gamma: float = 0.98,
        model_variant: str = "m2",
        ablate_uncertainty_maps_zero: bool = False,
        ablate_film_identity: bool = False,
        settings: RuntimeSettings | None = None,
    ) -> "Stage2ToStage7Trainer":
        dev = resolve_device(device)
        settings = settings if settings is not None else RuntimeSettings()
        head_width = getattr(model, "d_model", settings.d_model)
        if int(head_width) != int(settings.d_model):
            raise ValueError(f"Stage 6 head d_model={head_width} does not match settings.d_model={settings.d_model}")
        model = model.to(dev)
        runtime_graph = FailureAwarePhysioPipelineTorch(
            fs_hz=fs_hz,
            noise_pools_dir=noise_pools_dir,
            device=dev,
            model_variant=model_variant,
            ablate_uncertainty_maps_zero=bool(ablate_uncertainty_maps_zero),
            ablate_film_identity=bool(ablate_film_identity),
            settings=settings,
        )
        if optimizer is None:
            optimizer = torch.optim.AdamW(
                chain(model.parameters(), runtime_graph.encoder.parameters(), runtime_graph.stage4_model.parameters()),
                lr=float(lr),
                weight_decay=float(weight_decay),
            )
        if scheduler is None:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=int(scheduler_step_size),
                gamma=float(scheduler_gamma),
            )
        amp_active = bool(amp_enabled) and dev.type == "cuda"
        return cls(
            model=model,
            runtime_graph=runtime_graph,
            optimizer=optimizer,
            scheduler=scheduler,
            device=dev,
            amp_enabled=amp_active,
            scaler=build_grad_scaler(enabled=amp_active),
        )

    def forward_batch(self, batch: dict[str, Any], enforce_contracts: bool = True) -> dict[str, torch.Tensor]:
        if "noise_split" not in batch:
            raise KeyError("Batch must carry 'noise_split' (train/val/test) for Stage 2 noise sampling.")
        clean = batch["clean_ecg"].to(device=self.device, dtype=resolve_dtype("float32"))
        state = self.runtime_graph.run_with_model(
            clean_ecg=clean,
            stage6_model=self.model,
            mode=str(batch.get("mode", "baseline")),
            seed=batch_seed(batch),
            stage2_config=batch.get("stage2_config"),
            enforce_contracts=enforce_contracts,
            noise_split=str(batch["noise_split"]),
        )
        out = {
            "loss_total": state.stage7_loss_system["loss_total"],
            "clean_tensor": state.clean_ecg_normalized,
            "clean_raw_tensor": state.clean_ecg_tensor,
            "corrupted_tensor": state.stage3_preprocessed_tensor,
            "reconstructed_tensor": state.reconstruction_outputs["reconstructed_tensor"],
            "norm_median": state.norm_median,
            "norm_scale": state.norm_scale,
        }
        out.update(state.stage7_loss_system)
        return out

    def backward_step(self, loss: torch.Tensor) -> None:
        if self.amp_enabled:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def optimizer_step(self) -> None:
        if self.amp_enabled:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

    def all_trainable_parameters(self) -> list[torch.nn.Parameter]:
        """Return all trainable params across Stage 4/5/6 for clipping/checks."""
        return [
            *self.model.parameters(),
            *self.runtime_graph.encoder.parameters(),
            *self.runtime_graph.stage4_model.parameters(),
        ]

    def log_epoch_summary(self, *, epoch: int, total_epochs: int, metrics: dict[str, Any], duration_sec: float) -> None:
        """Print structured epoch-level training summary."""
        print_epoch_summary(epoch=epoch, total_epochs=total_epochs, metrics=metrics, duration_sec=duration_sec)

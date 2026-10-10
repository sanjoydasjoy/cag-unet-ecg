from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

# v4: model fixes of 2026-10-11 (only-used modules, residual learned FiLM, artifact-aware Stage 6,
#     dilated Stage 4, backbone/d_model in runtime_settings). v3 and older checkpoints are not loadable.
CONTRACT_VERSION = "stage2-stage7-locked-v4"
LEGACY_CONTRACTS: set[str] = set()


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    encoder: torch.nn.Module,
    stage4_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    epoch: int,
    seed_manifest: dict[str, Any],
    config_snapshot: dict[str, Any],
    best_metrics: dict[str, float | int] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save Stage 4/5/6 weights + optimizer/scheduler. ``extra`` carries resume state (history, RNG, scaler)."""
    model_variant = config_snapshot.get("model_variant")
    encoder_input_channels = config_snapshot.get("encoder_input_channels")
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),  # Backward-compatible alias for Stage 6
        "stage6_model_state_dict": model.state_dict(),
        "stage5_encoder_state_dict": encoder.state_dict(),
        "stage4_model_state_dict": stage4_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "seed_manifest": seed_manifest,
        "config_snapshot": config_snapshot,
        "best_metrics": best_metrics or {},
        "model_variant": model_variant,
        "encoder_input_channels": encoder_input_channels,
        "contract_version": CONTRACT_VERSION,
        "extra": extra or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    encoder: torch.nn.Module | None = None,
    stage4_model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    map_location: str | torch.device | None = None,
    expected_model_variant: str | None = None,
    expected_encoder_input_channels: int | None = None,
    require_full_state: bool = True,
) -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location)
    contract = payload.get("contract_version")
    if contract != CONTRACT_VERSION and contract not in LEGACY_CONTRACTS:
        raise RuntimeError(
            f"Contract version mismatch: got {contract}, expected {CONTRACT_VERSION} or legacy {LEGACY_CONTRACTS}"
        )
    stage6_state = payload.get("stage6_model_state_dict") or payload.get("model_state_dict")
    if stage6_state is None:
        raise RuntimeError("Checkpoint missing Stage 6 state_dict.")
    model.load_state_dict(stage6_state)
    if encoder is not None:
        stage5_state = payload.get("stage5_encoder_state_dict")
        if stage5_state is None:
            if require_full_state:
                raise RuntimeError("Checkpoint missing Stage 5 encoder state_dict.")
        else:
            encoder.load_state_dict(stage5_state)
    if stage4_model is not None:
        stage4_state = payload.get("stage4_model_state_dict")
        if stage4_state is None:
            if require_full_state:
                raise RuntimeError("Checkpoint missing Stage 4 model state_dict.")
        else:
            stage4_model.load_state_dict(stage4_state)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if expected_model_variant is not None and payload.get("model_variant") != expected_model_variant:
        raise RuntimeError(
            f"Checkpoint model_variant mismatch: checkpoint={payload.get('model_variant')} expected={expected_model_variant}"
        )
    if (
        expected_encoder_input_channels is not None
        and int(payload.get("encoder_input_channels", -1)) != int(expected_encoder_input_channels)
    ):
        raise RuntimeError(
            "Checkpoint encoder_input_channels mismatch: "
            f"checkpoint={payload.get('encoder_input_channels')} expected={expected_encoder_input_channels}"
        )
    return payload

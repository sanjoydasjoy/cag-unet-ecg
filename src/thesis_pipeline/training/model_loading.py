"""Rebuild a trained Stage 2 -> 7 model from a checkpoint for evaluation / inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from thesis_pipeline.pipeline.runtime_graph import build_reconstruction_head
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings
from thesis_pipeline.training.checkpointing import load_checkpoint
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer


def read_checkpoint_payload(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=map_location)


def settings_from_payload(payload: dict[str, Any]) -> RuntimeSettings:
    snap = payload.get("config_snapshot") or {}
    data = snap.get("runtime_settings")
    if data is None:
        raise RuntimeError(
            "Checkpoint has no runtime_settings in config_snapshot; it predates the research lock "
            "and cannot be evaluated with the locked pipeline."
        )
    return RuntimeSettings.from_dict(data)


def build_trainer_from_checkpoint(
    checkpoint_path: Path,
    *,
    noise_pools_dir: Path,
    device: torch.device,
    fs_hz: float = 500.0,
    ablate_uncertainty_maps_zero: bool = False,
    ablate_film_identity: bool = False,
) -> tuple[Stage2ToStage7Trainer, dict[str, Any]]:
    """Load weights and the runtime settings the model was trained with. Models are set to eval mode."""
    payload = read_checkpoint_payload(checkpoint_path, map_location=device)
    variant = payload.get("model_variant")
    if variant not in {"m0", "m1", "m2"}:
        raise RuntimeError(f"Checkpoint has unsupported model_variant={variant!r}")
    settings = settings_from_payload(payload)
    trainer = Stage2ToStage7Trainer.build(
        model=build_reconstruction_head(settings, str(variant)),
        optimizer=None,
        scheduler=None,
        fs_hz=float(fs_hz),
        noise_pools_dir=noise_pools_dir,
        device=str(device),
        amp_enabled=False,
        model_variant=str(variant),
        ablate_uncertainty_maps_zero=ablate_uncertainty_maps_zero,
        ablate_film_identity=ablate_film_identity,
        settings=settings,
    )
    load_checkpoint(
        path=Path(checkpoint_path),
        model=trainer.model,
        encoder=trainer.runtime_graph.encoder,
        stage4_model=trainer.runtime_graph.stage4_model,
        optimizer=None,
        scheduler=None,
        map_location=device,
        expected_model_variant=str(variant),
        expected_encoder_input_channels=int(trainer.runtime_graph.encoder.encoder_input_channels),
        require_full_state=True,
    )
    trainer.model.eval()
    trainer.runtime_graph.encoder.eval()
    return trainer, payload

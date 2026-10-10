from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from thesis_pipeline.config import load_config
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead, split_by_official_folds
from thesis_pipeline.pipeline.runtime_graph import MultiTaskReconstructionHead
from thesis_pipeline.training.checkpointing import load_checkpoint
from thesis_pipeline.training.device import apply_determinism, resolve_device
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer


def _pick_record(df_split, fs: int, base_seed: int):
    chosen = df_split.sample(n=1, random_state=base_seed)
    ecg_id, row = next(chosen.iterrows())
    return int(ecg_id), row, str(row["filename_lr"]) if fs == 100 else str(row["filename_hr"])


def _read_checkpoint_meta(path: Path, *, map_location: str | torch.device) -> tuple[str | None, int | None]:
    payload = torch.load(path, map_location=map_location)
    return payload.get("model_variant"), payload.get("encoder_input_channels")


def main() -> None:
    ap = argparse.ArgumentParser(description="Restore checkpoint and verify deterministic replay")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--mode", choices=["baseline", "latent"], default="baseline")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--model-variant", choices=["m0", "m1", "m2"], default=None)
    ap.add_argument("--tolerance", type=float, default=1e-6)
    args = ap.parse_args()

    apply_determinism(seed=int(args.seed), deterministic_algorithms=True)
    cfg, paths = load_config()
    device = resolve_device(args.device)
    ckpt_meta_variant, ckpt_meta_in_ch = _read_checkpoint_meta(Path(args.checkpoint), map_location=device)
    model_variant = str(args.model_variant) if args.model_variant is not None else str(ckpt_meta_variant or "m2")
    expected_in_ch = 24 if model_variant == "m1" else 12
    if ckpt_meta_variant is not None and ckpt_meta_variant != model_variant:
        raise RuntimeError(
            f"Checkpoint model_variant mismatch: checkpoint={ckpt_meta_variant} requested={model_variant}"
        )
    if ckpt_meta_in_ch is not None and int(ckpt_meta_in_ch) != int(expected_in_ch):
        raise RuntimeError(
            f"Checkpoint encoder_input_channels mismatch: checkpoint={ckpt_meta_in_ch} expected={expected_in_ch}"
        )

    model = MultiTaskReconstructionHead(d_model=128, n_leads=12).to(device)
    trainer = Stage2ToStage7Trainer.build(
        model=model,
        optimizer=None,
        scheduler=None,
        fs_hz=float(args.fs),
        noise_pools_dir=paths.noise_pools_dir,
        device=str(device),
        amp_enabled=False,
        model_variant=model_variant,
    )
    payload = load_checkpoint(
        path=Path(args.checkpoint),
        model=trainer.model,
        encoder=trainer.runtime_graph.encoder,
        stage4_model=trainer.runtime_graph.stage4_model,
        optimizer=trainer.optimizer,
        scheduler=trainer.scheduler,
        map_location=device,
        expected_model_variant=model_variant,
        expected_encoder_input_channels=expected_in_ch,
        require_full_state=True,
    )

    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    val_df = split_by_official_folds(df)["val"]
    ecg_id, row, rel = _pick_record(val_df, fs=int(args.fs), base_seed=int(args.seed))
    clean_np, _fields = read_clean_ecg_time_lead(paths.ptbxl_root / rel, expected_fs=int(args.fs))
    clean = torch.as_tensor(clean_np, device=device)

    batch = {
        "clean_ecg": clean.unsqueeze(0),
        "seed": int(args.seed),
        "mode": str(args.mode),
        "stage2_config": cfg.get("corruption", {}).get(args.mode, None),
    }
    trainer.model.eval()
    trainer.runtime_graph.encoder.eval()
    with torch.no_grad():
        out1 = trainer.forward_batch(batch, enforce_contracts=True)
        out2 = trainer.forward_batch(batch, enforce_contracts=True)
    delta = torch.max(torch.abs(out1["reconstructed_tensor"] - out2["reconstructed_tensor"])).item()
    if delta > float(args.tolerance):
        raise RuntimeError(f"Deterministic replay failed: max_delta={delta} > tolerance={args.tolerance}")

    result = {
        "checkpoint": args.checkpoint,
        "loaded_epoch": int(payload["epoch"]),
        "contract_version": payload["contract_version"],
        "model_variant": model_variant,
        "encoder_input_channels": int(expected_in_ch),
        "ecg_id": ecg_id,
        "max_reconstruction_delta": float(delta),
        "loss_total": float(out1["loss_total"].detach().cpu()),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

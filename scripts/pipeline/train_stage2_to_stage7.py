from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from thesis_pipeline.config import load_config
from thesis_pipeline.data.ecg_dataset import PTBXLECGDataset
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, split_by_official_folds
from thesis_pipeline.experiment.baff_batching import sample_batches, stable_seed
from thesis_pipeline.experiment.layout import ensure_stage2_layout
from thesis_pipeline.pipeline.runtime_graph import MultiTaskReconstructionHead
from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs, Stage5Inputs
from thesis_pipeline.training.checkpointing import load_checkpoint, save_checkpoint
from thesis_pipeline.training.device import apply_determinism, resolve_device
from thesis_pipeline.training.loops import LoopConfig, evaluate_one_epoch, train_one_epoch
from thesis_pipeline.training.progress_log import log_live
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer
from thesis_pipeline.evaluation.metric_registry import MetricRegistryConfig, evaluation_metadata
from thesis_pipeline.evaluation.peak_utils import DEFAULT_PEAK_MATCH_TOLERANCE_MS


def _ensure_contract_state(state) -> None:
    if not isinstance(state.stage4_uncertainty_outputs, Stage4Outputs):
        raise TypeError("Stage 4 output contract violation")
    if not isinstance(state.stage5_encoder_inputs, Stage5Inputs):
        raise TypeError("Stage 5 input contract violation")
    if state.stage5_encoder_inputs.ecg_tensor is not state.stage3_preprocessed_tensor:
        raise ValueError("Stage 5 must consume Stage 3 tensor directly")
    if state.stage5_encoder_inputs.uncertainty_outputs is not state.stage4_uncertainty_outputs:
        raise ValueError("Stage 5 must consume Stage 4 outputs directly")


def _collate_runtime(samples: list[dict[str, Any]]) -> dict[str, Any]:
    clean = torch.stack([s["clean_ecg"] for s in samples], dim=0)
    ecg_ids = [int(s["ecg_id"]) for s in samples]
    split = str(samples[0]["split"]) if samples else "unknown"
    return {"clean_ecg": clean, "ecg_ids": ecg_ids, "split": split}


def _loader_to_runtime_batches(
    loader: DataLoader,
    *,
    split_name: str,
    base_seed: int,
    epoch: int,
    mode: str,
    stage2_config: dict[str, Any] | None,
    seed_records: list[dict[str, int]],
):
    for step, item in enumerate(loader):
        ecg_ids = [int(x) for x in item["ecg_ids"]]
        step_seed = None
        for ecg_id in ecg_ids:
            seed = stable_seed(split_name, ecg_id, base_seed, epoch, step)
            seed_records.append({"epoch": int(epoch), "step": int(step), "ecg_id": int(ecg_id), "seed": int(seed)})
            if step_seed is None:
                step_seed = int(seed)
        yield {
            "clean_ecg": item["clean_ecg"],
            "seed": int(step_seed if step_seed is not None else base_seed),
            "mode": mode,
            "stage2_config": stage2_config,
            "ecg_ids": ecg_ids,
            "split": split_name,
            "epoch": int(epoch),
            "step": int(step),
        }


def _params_equal(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    params_a = list(a.parameters())
    params_b = list(b.parameters())
    if len(params_a) != len(params_b):
        return False
    for p1, p2 in zip(params_a, params_b):
        if not torch.equal(p1.detach().cpu(), p2.detach().cpu()):
            return False
    return True


def _enable_live_stdio() -> None:
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)


def main() -> None:
    _enable_live_stdio()
    ap = argparse.ArgumentParser(description="PyTorch-native contract-safe Stage2->Stage7 training")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--mode", choices=["baseline", "latent"], default="baseline")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--steps-per-epoch", type=int, default=3)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None, help="Alias for --base-seed (BAFF runner)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--scheduler-step-size", type=int, default=1)
    ap.add_argument("--scheduler-gamma", type=float, default=0.98)
    ap.add_argument("--grad-clip-norm", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--model-variant", choices=["m0", "m1", "m2"], default="m2")
    ap.add_argument("--ablate-u-zero", action="store_true", help="Set Stage-4 uncertainty maps to zero before Stage-5.")
    ap.add_argument("--ablate-film-off", action="store_true", help="Disable FiLM by forcing gamma=1, beta=0.")
    ap.add_argument(
        "--ablate-stage6-scaling-off",
        action="store_true",
        help="Disable Stage-6 corruption-probability scaling (recon *= 1 + probs).",
    )
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--full-dataset-epoch", action="store_true", help="Use full DataLoader traversal for each epoch")
    ap.add_argument("--num-workers", type=int, default=0, help="DataLoader workers for full-dataset mode")
    ap.add_argument("--verify-checkpoint-roundtrip", action="store_true", help="Reload final checkpoint and verify stage4/5/6 equality")
    ap.add_argument("--save-debug-tensors", action="store_true")
    ap.add_argument("--checkpoint-dir", type=str, default=None, help="If set, write best_model.pt and run_manifest.json here")
    ap.add_argument("--run-id", type=str, default=None, help="Optional run id override for logs/manifests")
    ap.add_argument("--metrics-json", type=str, default=None, help="Write final validation metrics JSON (BAFF)")
    ap.add_argument("--verbose-steps", action="store_true", help="Enable sparse step-level logging")
    ap.add_argument("--log-every-n-steps", type=int, default=25, help="Step log frequency when --verbose-steps is on")
    ap.add_argument("--eval-lead-index", type=int, default=1, help="0-based PTB-XL lead index for advanced eval metrics")
    ap.add_argument(
        "--peak-match-tolerance-ms",
        type=float,
        default=DEFAULT_PEAK_MATCH_TOLERANCE_MS,
        help="R-peak matching tolerance for morphology/fiducial evaluation (ms)",
    )
    args = ap.parse_args()

    base_seed = int(args.base_seed if args.seed is None else args.seed)
    apply_determinism(seed=base_seed, deterministic_algorithms=True)
    cfg, paths = load_config()
    layout = ensure_stage2_layout(paths.outputs_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = str(args.run_id) if args.run_id else f"{timestamp}_train_{args.mode}"
    run_dir = layout.runs / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = layout.logs / f"{run_id}.log"
    manifest_path = layout.manifests / f"{run_id}_batch_manifest.jsonl"
    metrics_path = layout.metrics / f"{run_id}_epoch_metrics.csv"
    seed_registry_path = layout.seed_registry / f"{run_id}_seeds.json"

    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    splits = split_by_official_folds(df)
    train_df = splits["train"]
    val_df = splits["val"]
    if train_df.empty:
        raise SystemExit("Train split is empty")
    if val_df.empty:
        raise SystemExit("Val split is empty")

    device = resolve_device(args.device)
    model = MultiTaskReconstructionHead(d_model=128, n_leads=12).to(device)
    trainer = Stage2ToStage7Trainer.build(
        model=model,
        optimizer=None,
        scheduler=None,
        fs_hz=float(args.fs),
        noise_pools_dir=paths.noise_pools_dir,
        device=str(device),
        amp_enabled=bool(args.amp),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        scheduler_step_size=int(args.scheduler_step_size),
        scheduler_gamma=float(args.scheduler_gamma),
        model_variant=str(args.model_variant),
        ablate_uncertainty_maps_zero=bool(args.ablate_u_zero),
        ablate_film_identity=bool(args.ablate_film_off),
        ablate_stage6_prob_scaling_off=bool(args.ablate_stage6_scaling_off),
    )
    optimizer = trainer.optimizer
    scheduler = trainer.scheduler

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    print("=" * 72, flush=True)
    print("Stage2->Stage7 Training Runtime", flush=True)
    print(f"CUDA available      : {torch.cuda.is_available()}", flush=True)
    print(f"GPU name            : {device_name}", flush=True)
    print(f"Current device      : {device}", flush=True)
    print(f"Batch size          : {int(args.batch_size)}", flush=True)
    print(f"Deterministic mode  : {torch.are_deterministic_algorithms_enabled()}", flush=True)
    print(f"cuDNN enabled       : {torch.backends.cudnn.enabled}", flush=True)
    print(f"AMP enabled         : {bool(args.amp)}", flush=True)
    print(f"CUBLAS_WORKSPACE    : {os.environ.get('CUBLAS_WORKSPACE_CONFIG', '<unset>')}", flush=True)
    print(f"Ablate u=0          : {bool(args.ablate_u_zero)}", flush=True)
    print(f"Ablate FiLM         : {bool(args.ablate_film_off)}", flush=True)
    print(f"Ablate Stage6 scale : {bool(args.ablate_stage6_scaling_off)}", flush=True)
    print("=" * 72, flush=True)

    all_seed_records: list[dict[str, int]] = []
    epoch_rows: list[dict[str, float | int]] = []
    manifest_rows: list[dict[str, Any]] = []
    loop_cfg = LoopConfig(
        grad_clip_norm=float(args.grad_clip_norm),
        amp_enabled=bool(args.amp),
        amp_dtype=torch.float16,
        fs_hz=float(args.fs),
        lead_index=int(args.eval_lead_index),
        peak_match_tolerance_ms=float(args.peak_match_tolerance_ms),
        include_validation_advanced_metrics=True,
        verbose_steps=bool(args.verbose_steps),
        log_every_n_steps=int(args.log_every_n_steps),
        contract_checks=True,
    )

    best_val_rmse = float("inf")
    best_val_pcc = float("-inf")
    best_val_prd = float("inf")
    best_epoch = -1
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    best_model_path: Path | None = None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_model_path = checkpoint_dir / "best_model.pt"

    full_dataset_mode = bool(args.full_dataset_epoch)
    train_dataset = None
    val_dataset = None
    train_batches_per_epoch = int(args.steps_per_epoch)
    val_batches_per_epoch = max(1, int(args.steps_per_epoch // 2))
    if full_dataset_mode:
        train_dataset = PTBXLECGDataset(split="train", paths=paths, cfg=cfg, fs_hz=int(args.fs), return_torch=True)
        val_dataset = PTBXLECGDataset(split="val", paths=paths, cfg=cfg, fs_hz=int(args.fs), return_torch=True)
        train_batches_per_epoch = (len(train_dataset) + int(args.batch_size) - 1) // int(args.batch_size)
        val_batches_per_epoch = (len(val_dataset) + int(args.batch_size) - 1) // int(args.batch_size)
        est_sec_per_batch = 2.0 if torch.cuda.is_available() else 4.0
        est_epoch_minutes = (train_batches_per_epoch * est_sec_per_batch) / 60.0
        print(f"Dataset sizes: train={len(train_dataset)} val={len(val_dataset)} test={len(splits['test'])}", flush=True)
        print(
            f"Batches/epoch (batch_size={int(args.batch_size)}): train={train_batches_per_epoch} val={val_batches_per_epoch}",
            flush=True,
        )
        print(
            f"Estimated epoch runtime (initial rough estimate): ~{est_epoch_minutes:.1f} minutes",
            flush=True,
        )

    with log_path.open("w", encoding="utf-8") as flog:
        for epoch in range(int(args.epochs)):
            epoch_t0 = time.perf_counter()
            epoch_label = f"Epoch {epoch + 1}/{int(args.epochs)}"
            if bool(args.verbose_steps):
                log_live(f"\n=== {epoch_label} ===")
            if full_dataset_mode:
                if train_dataset is None or val_dataset is None:
                    raise RuntimeError("Full dataset mode misconfigured: datasets not initialized.")
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=int(args.batch_size),
                    shuffle=True,
                    num_workers=int(args.num_workers),
                    generator=torch.Generator().manual_seed(base_seed + epoch),
                    collate_fn=_collate_runtime,
                    pin_memory=torch.cuda.is_available(),
                )
                val_loader = DataLoader(
                    val_dataset,
                    batch_size=int(args.batch_size),
                    shuffle=False,
                    num_workers=int(args.num_workers),
                    collate_fn=_collate_runtime,
                    pin_memory=torch.cuda.is_available(),
                )
                seed_records_train: list[dict[str, int]] = []
                seed_records_val: list[dict[str, int]] = []
                train_batches = _loader_to_runtime_batches(
                    train_loader,
                    split_name="train",
                    base_seed=base_seed,
                    epoch=epoch,
                    mode=str(args.mode),
                    stage2_config=cfg.get("corruption", {}).get(args.mode, None),
                    seed_records=seed_records_train,
                )
                val_batches = _loader_to_runtime_batches(
                    val_loader,
                    split_name="val",
                    base_seed=base_seed,
                    epoch=epoch,
                    mode=str(args.mode),
                    stage2_config=cfg.get("corruption", {}).get(args.mode, None),
                    seed_records=seed_records_val,
                )
                n_train_steps = len(train_loader)
                n_val_steps = len(val_loader)
            else:
                train_batches, seed_records_train = sample_batches(
                    train_df,
                    split_name="train",
                    ptbxl_root=paths.ptbxl_root,
                    fs=int(args.fs),
                    batch_size=int(args.batch_size),
                    steps=int(args.steps_per_epoch),
                    base_seed=base_seed,
                    epoch=epoch,
                    mode=str(args.mode),
                    stage2_config=cfg.get("corruption", {}).get(args.mode, None),
                )
                val_batches, seed_records_val = sample_batches(
                    val_df,
                    split_name="val",
                    ptbxl_root=paths.ptbxl_root,
                    fs=int(args.fs),
                    batch_size=int(args.batch_size),
                    steps=max(1, int(args.steps_per_epoch // 2)),
                    base_seed=base_seed,
                    epoch=epoch,
                    mode=str(args.mode),
                    stage2_config=cfg.get("corruption", {}).get(args.mode, None),
                )
                n_train_steps = len(train_batches)
                n_val_steps = len(val_batches)

            all_seed_records.extend(seed_records_train)
            all_seed_records.extend(seed_records_val)
            if n_train_steps <= 0:
                raise RuntimeError("No valid training batches (fs mismatch or read issues).")
            if n_val_steps <= 0:
                raise RuntimeError("No valid validation batches (fs mismatch or read issues).")

            train_metrics = train_one_epoch(
                trainer=trainer,
                batches=train_batches,
                loop_cfg=loop_cfg,
                show_progress=bool(args.verbose_steps),
                total_steps=n_train_steps,
                epoch_label=epoch_label,
            )
            val_metrics = evaluate_one_epoch(
                trainer=trainer,
                batches=val_batches,
                loop_cfg=loop_cfg,
                show_progress=bool(args.verbose_steps),
                total_steps=n_val_steps,
                epoch_label=epoch_label,
            )
            if scheduler is not None:
                scheduler.step()
            epoch_dt = time.perf_counter() - epoch_t0

            epoch_rows.append(
                {
                    "epoch": epoch,
                    "train_loss_total": float(train_metrics["loss_total"]),
                    "val_loss_total": float(val_metrics["loss_total"]),
                    "train_rmse": float(train_metrics["rmse"]),
                    "val_rmse": float(val_metrics["rmse"]),
                    "train_corr": float(train_metrics["corr"]),
                    "val_corr": float(val_metrics["corr"]),
                    "train_pcc": float(train_metrics["pcc"]),
                    "val_pcc": float(val_metrics["pcc"]),
                    "train_prd": float(train_metrics["prd"]),
                    "val_prd": float(val_metrics["prd"]),
                    "train_mae": float(train_metrics["mae"]),
                    "val_mae": float(val_metrics["mae"]),
                    "train_snr": float(train_metrics["snr"]),
                    "val_snr": float(val_metrics["snr"]),
                    "train_snr_imp": float(train_metrics["snr_imp"]),
                    "val_snr_imp": float(val_metrics["snr_imp"]),
                    "val_pr_error_ms": float(val_metrics.get("pr_error_ms", float("nan"))),
                    "val_qrs_error_ms": float(val_metrics.get("qrs_error_ms", float("nan"))),
                    "val_qt_error_ms": float(val_metrics.get("qt_error_ms", float("nan"))),
                    "val_qtc_error_ms": float(val_metrics.get("qtc_error_ms", float("nan"))),
                    "val_r_peak_timing_error_ms": float(val_metrics.get("r_peak_timing_error_ms", float("nan"))),
                    "val_r_peak_amplitude_error": float(val_metrics.get("r_peak_amplitude_error", float("nan"))),
                    "val_fiducial_pcc": float(val_metrics.get("fiducial_pcc", float("nan"))),
                    "val_psd_similarity": float(val_metrics.get("psd_similarity", float("nan"))),
                    "val_spectral_distance": float(val_metrics.get("spectral_distance", float("nan"))),
                    "val_beat_coverage_ratio": float(val_metrics.get("beat_coverage_ratio", float("nan"))),
                    "val_morphology_beat_coverage_ratio": float(
                        val_metrics.get("morphology_beat_coverage_ratio", float("nan"))
                    ),
                    "val_fiducial_beat_coverage_ratio": float(
                        val_metrics.get("fiducial_beat_coverage_ratio", float("nan"))
                    ),
                    "val_morphology_total_records": float(val_metrics.get("morphology_total_records", float("nan"))),
                    "val_morphology_success_records": float(val_metrics.get("morphology_success_records", float("nan"))),
                    "val_morphology_failed_records": float(val_metrics.get("morphology_failed_records", float("nan"))),
                    "val_morphology_success_rate": float(val_metrics.get("morphology_success_rate", float("nan"))),
                    "val_fiducial_total_records": float(val_metrics.get("fiducial_total_records", float("nan"))),
                    "val_fiducial_success_records": float(val_metrics.get("fiducial_success_records", float("nan"))),
                    "val_fiducial_failed_records": float(val_metrics.get("fiducial_failed_records", float("nan"))),
                    "val_fiducial_success_rate": float(val_metrics.get("fiducial_success_rate", float("nan"))),
                    "val_frequency_total_records": float(val_metrics.get("frequency_total_records", float("nan"))),
                    "val_frequency_success_records": float(val_metrics.get("frequency_success_records", float("nan"))),
                    "val_frequency_failed_records": float(val_metrics.get("frequency_failed_records", float("nan"))),
                    "val_frequency_success_rate": float(val_metrics.get("frequency_success_rate", float("nan"))),
                    "train_skipped_batches": int(train_metrics.get("skipped_batches", 0.0)),
                    "val_skipped_batches": int(val_metrics.get("skipped_batches", 0.0)),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                }
            )
            flog.write(
                f"epoch={epoch} train_loss={train_metrics['loss_total']:.6f} val_loss={val_metrics['loss_total']:.6f} "
                f"train_rmse={train_metrics['rmse']:.6f} val_rmse={val_metrics['rmse']:.6f}\n"
            )
            trainer.log_epoch_summary(
                epoch=epoch + 1,
                total_epochs=int(args.epochs),
                metrics=epoch_rows[-1],
                duration_sec=epoch_dt,
            )

            if args.model_variant == "m2":
                if float(val_metrics["pcc"]) > best_val_pcc:
                    best_val_rmse = float(val_metrics["rmse"])
                    best_val_pcc = float(val_metrics["pcc"])
                    best_val_prd = float(val_metrics["prd"])
                    best_epoch = epoch
                    if best_model_path is not None:
                        best_config_snapshot = {
                            "mode": str(args.mode),
                            "train_arm": str(args.mode),
                            "fs": int(args.fs),
                            "lr": float(args.lr),
                            "weight_decay": float(args.weight_decay),
                            "scheduler_step_size": int(args.scheduler_step_size),
                            "scheduler_gamma": float(args.scheduler_gamma),
                            "batch_size": int(args.batch_size),
                            "steps_per_epoch": int(train_batches_per_epoch),
                            "val_steps_per_epoch": int(val_batches_per_epoch),
                            "full_dataset_epoch": bool(full_dataset_mode),
                            "train_dataset_size": int(len(train_df)),
                            "val_dataset_size": int(len(val_df)),
                            "epochs": int(args.epochs),
                            "base_seed": base_seed,
                            "model_variant": str(args.model_variant),
                            "encoder_input_channels": int(trainer.runtime_graph.encoder.encoder_input_channels),
                            "ablate_u_zero": bool(args.ablate_u_zero),
                            "ablate_film_off": bool(args.ablate_film_off),
                            "ablate_stage6_scaling_off": bool(args.ablate_stage6_scaling_off),
                        }
                        save_checkpoint(
                            path=best_model_path,
                            model=trainer.model,
                            encoder=trainer.runtime_graph.encoder,
                            stage4_model=trainer.runtime_graph.stage4_model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            epoch=epoch,
                            seed_manifest={"base_seed": base_seed, "records": all_seed_records},
                            config_snapshot=best_config_snapshot,
                            best_metrics={
                                "best_epoch": int(best_epoch),
                                "best_val_rmse": float(best_val_rmse),
                                "best_val_pcc": float(best_val_pcc),
                                "best_val_prd": float(best_val_prd),
                            },
                        )
            elif float(val_metrics["rmse"]) < best_val_rmse:
                best_val_rmse = float(val_metrics["rmse"])
                best_val_pcc = float(val_metrics["pcc"])
                best_val_prd = float(val_metrics["prd"])
                best_epoch = epoch
                if best_model_path is not None:
                    best_config_snapshot = {
                        "mode": str(args.mode),
                        "train_arm": str(args.mode),
                        "fs": int(args.fs),
                        "lr": float(args.lr),
                        "weight_decay": float(args.weight_decay),
                        "scheduler_step_size": int(args.scheduler_step_size),
                        "scheduler_gamma": float(args.scheduler_gamma),
                        "batch_size": int(args.batch_size),
                        "steps_per_epoch": int(train_batches_per_epoch),
                        "val_steps_per_epoch": int(val_batches_per_epoch),
                        "full_dataset_epoch": bool(full_dataset_mode),
                        "train_dataset_size": int(len(train_df)),
                        "val_dataset_size": int(len(val_df)),
                        "epochs": int(args.epochs),
                        "base_seed": base_seed,
                        "model_variant": str(args.model_variant),
                        "encoder_input_channels": int(trainer.runtime_graph.encoder.encoder_input_channels),
                        "ablate_u_zero": bool(args.ablate_u_zero),
                        "ablate_film_off": bool(args.ablate_film_off),
                        "ablate_stage6_scaling_off": bool(args.ablate_stage6_scaling_off),
                    }
                    save_checkpoint(
                        path=best_model_path,
                        model=trainer.model,
                        encoder=trainer.runtime_graph.encoder,
                        stage4_model=trainer.runtime_graph.stage4_model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        seed_manifest={"base_seed": base_seed, "records": all_seed_records},
                        config_snapshot=best_config_snapshot,
                        best_metrics={
                            "best_epoch": int(best_epoch),
                            "best_val_rmse": float(best_val_rmse),
                            "best_val_pcc": float(best_val_pcc),
                            "best_val_prd": float(best_val_prd),
                        },
                    )

            if full_dataset_mode and train_dataset is not None:
                probe_idx = int((base_seed + epoch) % len(train_dataset))
                probe_sample = train_dataset[probe_idx]
                probe_ecg_id = int(probe_sample["ecg_id"])
                probe_seed = stable_seed("train", probe_ecg_id, base_seed, epoch, 0)
                probe_batch = {
                    "clean_ecg": probe_sample["clean_ecg"].unsqueeze(0),
                    "seed": int(probe_seed),
                    "mode": str(args.mode),
                    "stage2_config": cfg.get("corruption", {}).get(args.mode, None),
                }
            else:
                probe_batch = next(iter(train_batches))
            state = trainer.runtime_graph.run_with_model(
                clean_ecg=probe_batch["clean_ecg"].to(device=device),
                stage6_model=trainer.model,
                mode=str(args.mode),
                seed=int(probe_batch["seed"]),
                stage2_config=probe_batch["stage2_config"],
                enforce_contracts=True,
            )
            _ensure_contract_state(state)
            manifest_rows.append(
                {
                    "run_id": run_id,
                    "epoch": epoch,
                    "mode": args.mode,
                    "seed": int(probe_batch["seed"]),
                    "tensor_shapes": {
                        "clean": list(state.clean_ecg_tensor.shape),
                        "stage2": list(state.stage2_corrupted_tensor.shape),
                        "stage3": list(state.stage3_preprocessed_tensor.shape),
                        "stage4_uncertainty_maps": list(state.stage4_uncertainty_outputs.uncertainty_maps.shape),
                        "latent": list(state.stage5_latent_embeddings.shape),
                        "reconstruction": list(state.reconstruction_outputs["reconstructed_tensor"].shape),
                    },
                    "losses": {k: float(v.detach().cpu()) for k, v in state.stage7_loss_system.items()},
                }
            )

            if args.save_debug_tensors:
                np.save(layout.debug_tensors / f"{run_id}_epoch{epoch}_stage2.npy", state.stage2_corrupted_tensor.detach().cpu().numpy())
                np.save(layout.debug_tensors / f"{run_id}_epoch{epoch}_stage3.npy", state.stage3_preprocessed_tensor.detach().cpu().numpy())
                np.save(
                    layout.debug_tensors / f"{run_id}_epoch{epoch}_uncertainty.npy",
                    state.stage4_uncertainty_outputs.uncertainty_maps.detach().cpu().numpy(),
                )
                np.save(
                    layout.debug_tensors / f"{run_id}_epoch{epoch}_recon.npy",
                    state.reconstruction_outputs["reconstructed_tensor"].detach().cpu().numpy(),
                )

    with manifest_path.open("w", encoding="utf-8") as fman:
        for row in manifest_rows:
            fman.write(json.dumps(row) + "\n")

    seed_registry_path.write_text(json.dumps(all_seed_records, indent=2), encoding="utf-8")
    with metrics_path.open("w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(
            fcsv,
            fieldnames=[
                "epoch",
                "train_loss_total",
                "val_loss_total",
                "train_rmse",
                "val_rmse",
                "train_corr",
                "val_corr",
                "train_pcc",
                "val_pcc",
                "train_prd",
                "val_prd",
                "train_mae",
                "val_mae",
                "train_snr",
                "val_snr",
                "train_snr_imp",
                "val_snr_imp",
                "val_pr_error_ms",
                "val_qrs_error_ms",
                "val_qt_error_ms",
                "val_qtc_error_ms",
                "val_r_peak_timing_error_ms",
                "val_r_peak_amplitude_error",
                "val_fiducial_pcc",
                "val_psd_similarity",
                "val_spectral_distance",
                "val_beat_coverage_ratio",
                "val_morphology_beat_coverage_ratio",
                "val_fiducial_beat_coverage_ratio",
                "val_morphology_total_records",
                "val_morphology_success_records",
                "val_morphology_failed_records",
                "val_morphology_success_rate",
                "val_fiducial_total_records",
                "val_fiducial_success_records",
                "val_fiducial_failed_records",
                "val_fiducial_success_rate",
                "val_frequency_total_records",
                "val_frequency_success_records",
                "val_frequency_failed_records",
                "val_frequency_success_rate",
                "train_skipped_batches",
                "val_skipped_batches",
                "lr",
            ],
        )
        writer.writeheader()
        writer.writerows(epoch_rows)

    final_val = epoch_rows[-1] if epoch_rows else {}
    config_snapshot = {
        "mode": str(args.mode),
        "train_arm": str(args.mode),
        "fs": int(args.fs),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "scheduler_step_size": int(args.scheduler_step_size),
        "scheduler_gamma": float(args.scheduler_gamma),
        "batch_size": int(args.batch_size),
        "steps_per_epoch": int(train_batches_per_epoch),
        "val_steps_per_epoch": int(val_batches_per_epoch),
        "full_dataset_epoch": bool(full_dataset_mode),
        "train_dataset_size": int(len(train_df)),
        "val_dataset_size": int(len(val_df)),
        "epochs": int(args.epochs),
        "base_seed": base_seed,
        "model_variant": str(args.model_variant),
        "encoder_input_channels": int(trainer.runtime_graph.encoder.encoder_input_channels),
        "ablate_u_zero": bool(args.ablate_u_zero),
        "ablate_film_off": bool(args.ablate_film_off),
        "ablate_stage6_scaling_off": bool(args.ablate_stage6_scaling_off),
    }

    ckpt_path = layout.checkpoints / f"{run_id}_stage6_torch.pt"
    save_checkpoint(
        path=ckpt_path,
        model=trainer.model,
        encoder=trainer.runtime_graph.encoder,
        stage4_model=trainer.runtime_graph.stage4_model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=int(args.epochs) - 1,
        seed_manifest={"base_seed": base_seed, "records": all_seed_records},
        config_snapshot=config_snapshot,
        best_metrics={
            "best_epoch": int(best_epoch),
            "best_val_rmse": float(best_val_rmse),
            "best_val_pcc": float(best_val_pcc),
            "best_val_prd": float(best_val_prd),
        },
    )

    if checkpoint_dir is not None:
        if best_model_path is None:
            raise RuntimeError("best_model_path unexpectedly unset despite checkpoint_dir.")
        if not best_model_path.exists():
            save_checkpoint(
                path=best_model_path,
                model=trainer.model,
                encoder=trainer.runtime_graph.encoder,
                stage4_model=trainer.runtime_graph.stage4_model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=int(args.epochs) - 1,
                seed_manifest={"base_seed": base_seed, "records": all_seed_records},
                config_snapshot=config_snapshot,
                best_metrics={
                    "best_epoch": int(best_epoch),
                    "best_val_rmse": float(best_val_rmse),
                    "best_val_pcc": float(best_val_pcc),
                    "best_val_prd": float(best_val_prd),
                },
            )

        run_manifest = {
            "protocol": "BAFF",
            "run_id": run_id,
            "train_arm": str(args.mode),
            "base_seed": base_seed,
            "best_epoch": best_epoch,
            "best_val_rmse": best_val_rmse,
            "best_val_pcc": best_val_pcc,
            "best_val_prd": best_val_prd,
            "checkpoint": str(best_model_path.resolve()),
            "final_checkpoint": str(ckpt_path.resolve()),
            "metrics_csv": str(metrics_path.resolve()),
            "config_snapshot": config_snapshot,
        }
        (checkpoint_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    val_metrics_json = {
        "protocol": "BAFF",
        "train_arm": str(args.mode),
        "run_id": run_id,
        "base_seed": base_seed,
        "best_epoch": best_epoch,
        "best_val_rmse": best_val_rmse,
        "final_val_rmse": float(final_val.get("val_rmse", float("nan"))),
        "final_val_corr": float(final_val.get("val_corr", float("nan"))),
        "final_val_pcc": float(final_val.get("val_pcc", float("nan"))),
        "final_val_prd": float(final_val.get("val_prd", float("nan"))),
        "final_val_mae": float(final_val.get("val_mae", float("nan"))),
        "final_val_snr": float(final_val.get("val_snr", float("nan"))),
        "final_val_snr_imp": float(final_val.get("val_snr_imp", float("nan"))),
        "final_val_pr_error_ms": float(final_val.get("val_pr_error_ms", float("nan"))),
        "final_val_qrs_error_ms": float(final_val.get("val_qrs_error_ms", float("nan"))),
        "final_val_qt_error_ms": float(final_val.get("val_qt_error_ms", float("nan"))),
        "final_val_qtc_error_ms": float(final_val.get("val_qtc_error_ms", float("nan"))),
        "final_val_r_peak_timing_error_ms": float(final_val.get("val_r_peak_timing_error_ms", float("nan"))),
        "final_val_r_peak_amplitude_error": float(final_val.get("val_r_peak_amplitude_error", float("nan"))),
        "final_val_fiducial_pcc": float(final_val.get("val_fiducial_pcc", float("nan"))),
        "final_val_psd_similarity": float(final_val.get("val_psd_similarity", float("nan"))),
        "final_val_spectral_distance": float(final_val.get("val_spectral_distance", float("nan"))),
        "final_val_beat_coverage_ratio": float(final_val.get("val_beat_coverage_ratio", float("nan"))),
        "final_val_morphology_beat_coverage_ratio": float(
            final_val.get("val_morphology_beat_coverage_ratio", float("nan"))
        ),
        "final_val_fiducial_beat_coverage_ratio": float(
            final_val.get("val_fiducial_beat_coverage_ratio", float("nan"))
        ),
        "final_val_morphology_total_records": float(final_val.get("val_morphology_total_records", float("nan"))),
        "final_val_morphology_success_records": float(final_val.get("val_morphology_success_records", float("nan"))),
        "final_val_morphology_failed_records": float(final_val.get("val_morphology_failed_records", float("nan"))),
        "final_val_morphology_success_rate": float(final_val.get("val_morphology_success_rate", float("nan"))),
        "final_val_fiducial_total_records": float(final_val.get("val_fiducial_total_records", float("nan"))),
        "final_val_fiducial_success_records": float(final_val.get("val_fiducial_success_records", float("nan"))),
        "final_val_fiducial_failed_records": float(final_val.get("val_fiducial_failed_records", float("nan"))),
        "final_val_fiducial_success_rate": float(final_val.get("val_fiducial_success_rate", float("nan"))),
        "final_val_frequency_total_records": float(final_val.get("val_frequency_total_records", float("nan"))),
        "final_val_frequency_success_records": float(final_val.get("val_frequency_success_records", float("nan"))),
        "final_val_frequency_failed_records": float(final_val.get("val_frequency_failed_records", float("nan"))),
        "final_val_frequency_success_rate": float(final_val.get("val_frequency_success_rate", float("nan"))),
        "final_val_loss_total": float(final_val.get("val_loss_total", float("nan"))),
        "model_variant": str(args.model_variant),
        "encoder_input_channels": int(trainer.runtime_graph.encoder.encoder_input_channels),
        "ablate_u_zero": bool(args.ablate_u_zero),
        "ablate_film_off": bool(args.ablate_film_off),
        "ablate_stage6_scaling_off": bool(args.ablate_stage6_scaling_off),
        "checkpoint": str((best_model_path or ckpt_path).resolve()),
    }
    val_metrics_json.update(
        evaluation_metadata(
            MetricRegistryConfig(
                fs_hz=float(args.fs),
                lead_index=int(args.eval_lead_index),
                peak_match_tolerance_ms=float(args.peak_match_tolerance_ms),
            )
        )
    )
    if args.metrics_json:
        Path(args.metrics_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_json).write_text(json.dumps(val_metrics_json, indent=2), encoding="utf-8")

    if args.verify_checkpoint_roundtrip:
        model_reload = MultiTaskReconstructionHead(d_model=128, n_leads=12).to(device)
        trainer_reload = Stage2ToStage7Trainer.build(
            model=model_reload,
            optimizer=None,
            scheduler=None,
            fs_hz=float(args.fs),
            noise_pools_dir=paths.noise_pools_dir,
            device=str(device),
            amp_enabled=bool(args.amp),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            scheduler_step_size=int(args.scheduler_step_size),
            scheduler_gamma=float(args.scheduler_gamma),
            model_variant=str(args.model_variant),
            ablate_uncertainty_maps_zero=bool(args.ablate_u_zero),
            ablate_film_identity=bool(args.ablate_film_off),
            ablate_stage6_prob_scaling_off=bool(args.ablate_stage6_scaling_off),
        )
        reloaded = load_checkpoint(
            path=ckpt_path,
            model=trainer_reload.model,
            encoder=trainer_reload.runtime_graph.encoder,
            stage4_model=trainer_reload.runtime_graph.stage4_model,
            optimizer=trainer_reload.optimizer,
            scheduler=trainer_reload.scheduler,
            map_location=device,
            expected_model_variant=str(args.model_variant),
            expected_encoder_input_channels=int(trainer.runtime_graph.encoder.encoder_input_channels),
            require_full_state=True,
        )
        verify_result = {
            "checkpoint_path": str(ckpt_path.resolve()),
            "loaded_epoch": int(reloaded.get("epoch", -1)),
            "stage6_equal": _params_equal(trainer.model, trainer_reload.model),
            "stage5_encoder_equal": _params_equal(trainer.runtime_graph.encoder, trainer_reload.runtime_graph.encoder),
            "stage4_equal": _params_equal(trainer.runtime_graph.stage4_model, trainer_reload.runtime_graph.stage4_model),
        }
        verify_result["all_equal"] = bool(
            verify_result["stage6_equal"] and verify_result["stage5_encoder_equal"] and verify_result["stage4_equal"]
        )
        print(f"CHECKPOINT_ROUNDTRIP_VERIFY={json.dumps(verify_result)}", flush=True)

    print(f"run_id={run_id}")
    print(f"log={log_path}")
    print(f"manifest={manifest_path}")
    print(f"metrics={metrics_path}")
    print(f"seed_registry={seed_registry_path}")
    print(f"checkpoint={ckpt_path}")
    if best_model_path is not None:
        print(f"best_model={best_model_path}")
    print(f"BAFF_TRAIN_MANIFEST_JSON={json.dumps(val_metrics_json)}")


if __name__ == "__main__":
    main()

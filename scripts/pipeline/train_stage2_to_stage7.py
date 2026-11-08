"""Train the Stage 2 -> Stage 7 pipeline (M0/M1/M2) under the locked protocol.

Rules implemented here:
- data: frozen manifests (clean_train / clean_val), never raw folds
- noise: NSTDB time segments matched to the split (train noise for training, val noise for validation)
- validation corruption fixed per record across epochs
- one loss for every variant; checkpoint = lowest validation RMSE in mV
- runtime settings (MC passes, dropout, loss weights, filter, normalization) from configs/default.yaml,
  stored in every checkpoint

Outputs (one folder per run): outputs/runs/<run_id>/
  run_config.json  epoch_metrics.csv  best_model.pt  last_model.pt  run_summary.json  train.log

Example:
  python -u scripts/pipeline/train_stage2_to_stage7.py --model-variant m2 --mode baseline \
      --epochs 10 --batch-size 8 --num-workers 2 --amp
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# Deterministic cuBLAS must be configured before CUDA initializes.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
# Single-threaded NumPy/SciPy: the per-record Stage 2 work is ~2x faster this way, and DataLoader workers
# parallelize across records instead (measured 0.342 -> 0.088 s per batch of 8 with 3 workers).
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pandas as pd  # noqa: E402
import torch  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import TRAIN_MODES, stage2_config_for  # noqa: E402
from thesis_pipeline.data.ecg_dataset import PTBXLECGDataset  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata  # noqa: E402
from thesis_pipeline.data.splits import MANIFEST_INFO_FILE, select_split_metadata  # noqa: E402
from thesis_pipeline.evaluation.peak_utils import DEFAULT_PEAK_MATCH_TOLERANCE_MS  # noqa: E402
from thesis_pipeline.experiment.baff_batching import (  # noqa: E402
    count_ordered_batches,
    iter_ordered_batches,
)
from thesis_pipeline.pipeline.runtime_graph import build_reconstruction_head  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs, Stage5Inputs  # noqa: E402
from thesis_pipeline.training.checkpointing import load_checkpoint, save_checkpoint  # noqa: E402
from thesis_pipeline.training.convergence import EarlyStopper, out_of_time  # noqa: E402
from thesis_pipeline.training.data_loading import TRAIN_SPLIT, PreparedTrainDataset, make_train_loader, train_batches  # noqa: E402
from thesis_pipeline.training.device import apply_determinism, resolve_device  # noqa: E402
from thesis_pipeline.training.loops import LoopConfig, evaluate_one_epoch, train_one_epoch  # noqa: E402
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer  # noqa: E402

VAL_SPLIT = "clean_val"
CHECKPOINT_METRIC = "val_rmse_mv"


def _ensure_contract_state(state: Any) -> None:
    if not isinstance(state.stage4_uncertainty_outputs, Stage4Outputs):
        raise TypeError("Stage 4 output contract violation")
    if not isinstance(state.stage5_encoder_inputs, Stage5Inputs):
        raise TypeError("Stage 5 input contract violation")
    if state.stage5_encoder_inputs.ecg_tensor is not state.stage3_preprocessed_tensor:
        raise ValueError("Stage 5 must consume Stage 3 tensor directly")
    if state.stage5_encoder_inputs.uncertainty_outputs is not state.stage4_uncertainty_outputs:
        raise ValueError("Stage 5 must consume Stage 4 outputs directly")


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    # Checkpoints load with map_location=device, which moves these ByteTensors; RNG APIs need CPU tensors.
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])


def _manifest_info(splits_dir: Path) -> dict[str, Any]:
    return json.loads((splits_dir / MANIFEST_INFO_FILE).read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def _log(flog, msg: str) -> None:
    print(msg, flush=True)
    flog.write(msg + "\n")
    flog.flush()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--mode", choices=list(TRAIN_MODES), default="baseline", help="Stage 2 corruption arm (mixed = training-only union)")
    ap.add_argument("--model-variant", choices=["m0", "m1", "m2"], default="m2")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum-steps", type=int, default=1, help="Effective batch = batch-size x grad-accum-steps")
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="Cap training batches per epoch (0 = full clean_train)")
    ap.add_argument("--max-val-batches", type=int, default=0, help="Cap validation batches (0 = full clean_val)")
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None, help="Alias for --base-seed")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument(
        "--schedule",
        choices=["plateau", "cosine", "step"],
        default="plateau",
        help="cosine = linear warm-up then cosine decay, stepped per optimizer step (default); step = legacy per-epoch StepLR",
    )
    ap.add_argument("--warmup-steps", type=int, default=200, help="Optimizer steps of linear LR warm-up")
    ap.add_argument("--early-stop-patience", type=int, default=5,
                    help="Stop after this many epochs without >0.2%% val RMSE improvement (0 = off; plateau schedule)")
    ap.add_argument("--anneal-epochs", type=int, default=0,
                    help="With --resume: continue from the checkpoint for this many epochs with a cosine LR decay to 1%% of the "
                         "current LR (final low-LR phase; early stopping off).")
    ap.add_argument("--max-hours", type=float, default=0.0,
                    help="Time budget: stop before an epoch that would exceed it (0 = none); resumable with --resume")
    ap.add_argument("--scheduler-step-size", type=int, default=1)
    ap.add_argument("--scheduler-gamma", type=float, default=0.98)
    ap.add_argument("--grad-clip-norm", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument(
        "--amp",
        action="store_true",
        help="fp16 mixed precision (CUDA only). Off by default: fp32 is the reference; use only after a 200-step check",
    )
    ap.add_argument("--num-workers", type=int, default=0, help="DataLoader workers for reading PTB-XL records")
    ap.add_argument("--ablate-u-zero", action="store_true", help="Set Stage 4 uncertainty maps to zero before Stage 5")
    ap.add_argument("--ablate-film-off", action="store_true", help="Disable FiLM (gamma=1, beta=0)")
    ap.add_argument("--backbone", choices=["v1", "v2", "u1"], default=None, help="Override model.backbone from the config")
    ap.add_argument("--d-model", type=int, default=None, help="Override model.d_model (encoder width; multiple of 8)")
    ap.add_argument(
        "--reliability-head",
        action="store_true",
        help="Enable the supervised lead/electrode reliability head and condition the encoder on it",
    )
    ap.add_argument("--val-advanced-metrics", action="store_true", help="Also run morphology/fiducial/frequency metrics on validation (slow)")
    ap.add_argument("--eval-lead-index", type=int, default=1, help="0-based lead for advanced metrics")
    ap.add_argument("--peak-match-tolerance-ms", type=float, default=DEFAULT_PEAK_MATCH_TOLERANCE_MS)
    ap.add_argument("--output-dir", type=str, default=None, help="Parent folder for runs (default outputs/runs)")
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--checkpoint-dir", type=str, default=None, help="Where best/last checkpoints go (default: the run folder)")
    ap.add_argument("--metrics-json", type=str, default=None, help="Also write the run summary JSON here")
    ap.add_argument("--resume", type=str, default=None, help="Resume from a last_model.pt of the same run")
    ap.add_argument("--verbose-steps", action="store_true")
    ap.add_argument("--log-every-n-steps", type=int, default=50)
    return ap


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    args = build_arg_parser().parse_args()
    if args.batch_size < 1 or args.grad_accum_steps < 1 or args.epochs < 1:
        raise SystemExit("--batch-size, --grad-accum-steps and --epochs must be >= 1")

    base_seed = int(args.base_seed if args.seed is None else args.seed)
    apply_determinism(seed=base_seed, deterministic_algorithms=True)
    cfg, paths = load_config()
    settings = RuntimeSettings.from_config(cfg)
    overrides: dict[str, Any] = {}
    if args.reliability_head:
        overrides["reliability_head"] = True
    if args.backbone is not None:
        overrides["backbone"] = str(args.backbone)
    if args.d_model is not None:
        overrides["d_model"] = int(args.d_model)
    if overrides:
        settings = dataclasses.replace(settings, **overrides)
    stage2_config = stage2_config_for(cfg, args.mode)

    run_id = args.run_id or f"{datetime.now():%Y%m%d_%H%M%S}_{args.model_variant}_{args.mode}_s{base_seed}"
    run_dir = (Path(args.output_dir) if args.output_dir else paths.outputs_dir / "runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else run_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best_model.pt"
    last_path = ckpt_dir / "last_model.pt"
    metrics_csv = run_dir / "epoch_metrics.csv"

    device = resolve_device(args.device)
    # Stage 2/3 of each training record runs inside the DataLoader workers (bit-identical, parallel).
    train_ds = PreparedTrainDataset(
        PTBXLECGDataset(split=TRAIN_SPLIT, paths=paths, cfg=cfg, fs_hz=int(args.fs), return_torch=True),
        fs_hz=float(args.fs), noise_pools_dir=paths.noise_pools_dir, settings=settings, mode=str(args.mode),
        stage2_config=stage2_config, base_seed=base_seed,
    )
    val_df = select_split_metadata(load_ptbxl_metadata(paths.ptbxl_database_csv), paths.splits_dir, VAL_SPLIT)
    n_train_batches = (len(train_ds) + args.batch_size - 1) // args.batch_size
    if args.steps_per_epoch > 0:
        n_train_batches = min(n_train_batches, int(args.steps_per_epoch))
    steps_per_epoch_opt = (n_train_batches + int(args.grad_accum_steps) - 1) // int(args.grad_accum_steps)
    total_optimizer_steps = steps_per_epoch_opt * int(args.epochs)

    trainer = Stage2ToStage7Trainer.build(
        model=build_reconstruction_head(settings, str(args.model_variant)),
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
        schedule=str(args.schedule),
        total_optimizer_steps=total_optimizer_steps,
        warmup_steps=int(args.warmup_steps),
        model_variant=str(args.model_variant),
        ablate_uncertainty_maps_zero=bool(args.ablate_u_zero),
        ablate_film_identity=bool(args.ablate_film_off),
        settings=settings,
    )

    run_config = {
        "run_id": run_id,
        "protocol": "train-to-convergence v1",
        "args": vars(args),
        "base_seed": base_seed,
        "model_variant": str(args.model_variant),
        "mode": str(args.mode),
        "train_split": TRAIN_SPLIT,
        "val_split": VAL_SPLIT,
        "n_train_records": len(train_ds),
        "n_val_records": int(len(val_df)),
        "split_manifests": _manifest_info(paths.splits_dir),
        "stage2_config": stage2_config,
        "runtime_settings": settings.to_dict(),
        "checkpoint_metric": CHECKPOINT_METRIC,
        "encoder_input_channels": int(trainer.runtime_graph.encoder.encoder_input_channels),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
    }
    config_snapshot = {
        "mode": str(args.mode),
        "train_arm": str(args.mode),
        "model_variant": str(args.model_variant),
        "encoder_input_channels": int(trainer.runtime_graph.encoder.encoder_input_channels),
        "runtime_settings": settings.to_dict(),
        "stage2_config": stage2_config,
        "base_seed": base_seed,
        "batch_size": int(args.batch_size),
        "grad_accum_steps": int(args.grad_accum_steps),
        "lr": float(args.lr),
        "fs": int(args.fs),
    }

    history: list[dict[str, Any]] = []
    stopper_state = None
    best_value = math.inf
    best_epoch = -1
    start_epoch = 0
    if args.resume:
        payload = load_checkpoint(
            path=Path(args.resume),
            model=trainer.model,
            encoder=trainer.runtime_graph.encoder,
            stage4_model=trainer.runtime_graph.stage4_model,
            optimizer=trainer.optimizer,
            scheduler=trainer.scheduler,
            map_location=device,
            expected_model_variant=str(args.model_variant),
            expected_encoder_input_channels=int(trainer.runtime_graph.encoder.encoder_input_channels),
            require_full_state=True,
        )
        extra = payload.get("extra") or {}
        history = list(extra.get("history", []))
        best_value = float(extra.get("best_value", math.inf))
        best_epoch = int(extra.get("best_epoch", -1))
        start_epoch = int(payload["epoch"]) + 1
        stopper_state = extra.get("early_stopper")
        if int(args.anneal_epochs) > 0:
            if not hasattr(trainer.scheduler, "begin_anneal"):
                raise SystemExit("--anneal-epochs needs --schedule plateau")
            trainer.scheduler.begin_anneal(int(args.anneal_epochs))
            args.epochs = start_epoch + int(args.anneal_epochs)
            args.early_stop_patience = 0
            stopper_state = None
        if extra.get("scaler") and trainer.amp_enabled:
            trainer.scaler.load_state_dict(extra["scaler"])
        _restore_rng_state(extra.get("rng", {}))
        if start_epoch >= int(args.epochs):
            raise SystemExit(f"Checkpoint already finished epoch {start_epoch - 1}; nothing to resume.")
    else:
        _write_json(run_dir / "run_config.json", run_config)

    loop_cfg = LoopConfig(
        grad_clip_norm=float(args.grad_clip_norm),
        amp_enabled=bool(trainer.amp_enabled),
        amp_dtype=torch.float16,
        fs_hz=float(args.fs),
        lead_index=int(args.eval_lead_index),
        peak_match_tolerance_ms=float(args.peak_match_tolerance_ms),
        include_validation_advanced_metrics=bool(args.val_advanced_metrics),
        verbose_steps=bool(args.verbose_steps),
        log_every_n_steps=int(args.log_every_n_steps),
        contract_checks=True,
        grad_accum_steps=int(args.grad_accum_steps),
    )
    n_val_batches = count_ordered_batches(len(val_df), args.batch_size, args.max_val_batches)

    with (run_dir / "train.log").open("a", encoding="utf-8") as flog:
        _log(flog, "=" * 72)
        _log(flog, f"run_id={run_id} variant={args.model_variant} mode={args.mode} seed={base_seed} device={device}")
        _log(flog, f"train={len(train_ds)} records ({n_train_batches} batches/epoch), val={len(val_df)} ({n_val_batches} batches)")
        _log(flog, f"batch={args.batch_size} x accum={args.grad_accum_steps} amp={trainer.amp_enabled} workers={args.num_workers}")
        _log(flog, f"start_epoch={start_epoch} epochs={args.epochs} checkpoint_metric={CHECKPOINT_METRIC}")
        _log(flog, "=" * 72)

        stopper = EarlyStopper.from_state(stopper_state, patience=int(args.early_stop_patience))
        stop_reason = "max_epochs"
        t_start = time.perf_counter()
        for epoch in range(start_epoch, int(args.epochs)):
            t0 = time.perf_counter()
            label = f"Epoch {epoch + 1}/{args.epochs}"
            loader = make_train_loader(
                train_ds,
                batch_size=int(args.batch_size),
                num_workers=int(args.num_workers),
                base_seed=base_seed,
                epoch=epoch,
                pin_memory=device.type == "cuda",
            )
            train_metrics = train_one_epoch(
                trainer=trainer,
                batches=train_batches(
                    loader,
                    base_seed=base_seed,
                    epoch=epoch,
                    mode=str(args.mode),
                    stage2_config=stage2_config,
                    max_steps=int(args.steps_per_epoch),
                ),
                loop_cfg=loop_cfg,
                show_progress=bool(args.verbose_steps),
                total_steps=n_train_batches,
                epoch_label=label,
            )
            val_batches = iter_ordered_batches(
                val_df,
                split_name=VAL_SPLIT,
                ptbxl_root=paths.ptbxl_root,
                fs=int(args.fs),
                batch_size=int(args.batch_size),
                base_seed=base_seed,
                mode=str(args.mode),
                stage2_config=stage2_config,
                max_batches=int(args.max_val_batches),
            )
            val_metrics = evaluate_one_epoch(
                trainer=trainer,
                batches=val_batches,
                loop_cfg=loop_cfg,
                show_progress=bool(args.verbose_steps),
                total_steps=n_val_batches,
                epoch_label=label,
            )
            lr_used = float(trainer.optimizer.param_groups[0]["lr"])
            if trainer.scheduler is not None and not trainer.scheduler_per_step:
                trainer.scheduler.step()
            if hasattr(trainer.scheduler, "epoch_end"):
                trainer.scheduler.epoch_end(float(val_metrics["rmse_mv"]))

            row: dict[str, Any] = {
                "epoch": epoch,
                "lr": lr_used,
                "epoch_seconds": time.perf_counter() - t0,
                "amp_scale": float(trainer.scaler.get_scale()) if trainer.amp_enabled else float("nan"),
            }
            row.update({f"train_{k}": float(v) for k, v in train_metrics.items() if isinstance(v, (int, float))})
            row.update({f"val_{k}": float(v) for k, v in val_metrics.items() if isinstance(v, (int, float))})
            history.append(row)
            pd.DataFrame(history).to_csv(metrics_csv, index=False)

            probe = next(
                iter_ordered_batches(
                    val_df.iloc[:1],
                    split_name=VAL_SPLIT,
                    ptbxl_root=paths.ptbxl_root,
                    fs=int(args.fs),
                    batch_size=1,
                    base_seed=base_seed,
                    mode=str(args.mode),
                    stage2_config=stage2_config,
                )
            )
            with torch.no_grad():
                state = trainer.runtime_graph.run_with_model(
                    clean_ecg=probe["clean_ecg"].to(device),
                    stage6_model=trainer.model,
                    mode=str(args.mode),
                    seed=probe["sample_seeds"],
                    stage2_config=stage2_config,
                    enforce_contracts=True,
                    noise_split=probe["noise_split"],
                )
            _ensure_contract_state(state)

            improved = math.isfinite(row[CHECKPOINT_METRIC]) and row[CHECKPOINT_METRIC] < best_value
            if improved:
                best_value = float(row[CHECKPOINT_METRIC])
                best_epoch = epoch
            best_metrics = {"best_epoch": best_epoch, "best_val_rmse_mv": best_value}
            extra = {
                "history": history,
                "best_value": best_value,
                "best_epoch": best_epoch,
                "scaler": trainer.scaler.state_dict() if trainer.amp_enabled else None,
                "rng": _rng_state(),
                "early_stopper": None,  # filled below, after this epoch's update
            }
            ckpt_kwargs = dict(
                model=trainer.model,
                encoder=trainer.runtime_graph.encoder,
                stage4_model=trainer.runtime_graph.stage4_model,
                optimizer=trainer.optimizer,
                scheduler=trainer.scheduler,
                epoch=epoch,
                seed_manifest={"base_seed": base_seed, "seed_rule": "record_seed(split, ecg_id, base_seed, epoch)"},
                config_snapshot=config_snapshot,
                best_metrics=best_metrics,
                extra=extra,
            )
            should_stop = int(args.early_stop_patience) > 0 and stopper.update(float(row[CHECKPOINT_METRIC]))
            extra["early_stopper"] = stopper.state_dict()
            if improved:
                save_checkpoint(path=best_path, **ckpt_kwargs)
            save_checkpoint(path=last_path, **ckpt_kwargs)


            _log(
                flog,
                f"{label} | train_loss={row['train_loss_total']:.4f} train_rmse_mv={row['train_rmse_mv']:.4f} "
                f"| val_loss={row['val_loss_total']:.4f} val_rmse_mv={row['val_rmse_mv']:.4f} val_pcc={row['val_pcc']:.4f} "
                f"| skipped train={int(row['train_skipped_batches'])} steps={int(row['train_skipped_optimizer_steps'])} "
                f"val={int(row['val_skipped_batches'])} | amp_scale={row['amp_scale']:.3g} | lr={lr_used:.2e} | "
                f"{row['epoch_seconds'] / 60:.1f} min"
                + (" | *best*" if improved else "")
                + f" | no-improvement epochs={stopper.epochs_since_best}",
            )
            if should_stop:
                stop_reason = "early_stopping"
                _log(flog, f"Early stopping: no >0.2% val improvement for {stopper.patience} epochs (best epoch {best_epoch + 1}).")
                break
            if int(args.anneal_epochs) > 0 and epoch + 1 >= int(args.epochs):
                stop_reason = "anneal_tail"
            if epoch + 1 < int(args.epochs) and out_of_time(time.perf_counter() - t_start, row["epoch_seconds"], float(args.max_hours)):
                stop_reason = "time_budget"
                _log(flog, f"Time budget of {args.max_hours} h reached after epoch {epoch + 1}: NOT converged; resume with --resume.")
                break

    final = history[-1]
    summary = {
        "run_id": run_id,
        "model_variant": str(args.model_variant),
        "mode": str(args.mode),
        "train_arm": str(args.mode),
        "base_seed": base_seed,
        "epochs_completed": len(history),
        "stop_reason": stop_reason,
        "converged": stop_reason in ("early_stopping", "anneal_tail"),
        "schedule": str(args.schedule),
        "checkpoint_metric": CHECKPOINT_METRIC,
        "best_epoch": best_epoch,
        "best_val_rmse_mv": best_value,
        "final_val_rmse_mv": float(final["val_rmse_mv"]),
        "final_val_pcc": float(final["val_pcc"]),
        "final_val_prd": float(final["val_prd"]),
        "checkpoint": str(best_path.resolve()) if best_path.exists() else str(last_path.resolve()),
        "best_checkpoint": str(best_path.resolve()) if best_path.exists() else None,
        "last_checkpoint": str(last_path.resolve()),
        "metrics_csv": str(metrics_csv.resolve()),
        "run_dir": str(run_dir.resolve()),
    }
    _write_json(run_dir / "run_summary.json", summary)
    if ckpt_dir.resolve() != run_dir.resolve():
        _write_json(ckpt_dir / "run_manifest.json", summary)
    if args.metrics_json:
        Path(args.metrics_json).parent.mkdir(parents=True, exist_ok=True)
        _write_json(Path(args.metrics_json), summary)
    print(f"RUN_SUMMARY_JSON={json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()

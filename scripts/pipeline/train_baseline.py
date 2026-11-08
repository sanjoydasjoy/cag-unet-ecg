"""Train a published / control baseline under EXACTLY the proposed model's data protocol (fair comparison).

Same as train_stage2_to_stage7.py in everything except the network: frozen clean_train / clean_val manifests,
on-the-fly Stage 2 corruption with per-record seeds (fresh noise every epoch), device filter, reference-free Stage 3
normalization, train to convergence (warm-up, LR halved on plateau, early stopping; training/convergence.py),
checkpoint = lowest validation RMSE in mV, exact resume.
Loss: MSE in Stage 3 space (the baselines' own standard loss).

Models:
  unet12    multi-lead 1D U-Net control baseline (517 K parameters)
  unet12_rel  the same U-Net plus supervised lead/electrode reliability heads (multi-task; loss = MSE + the proposed
            model's reliability BCE terms with the same weights)
  cbam_dae  CBAM-DAE (Chorney et al., BSPC 2023), faithful port, applied per lead on 512-sample windows (217 K)

Outputs: <output-dir>/<run_id>/ with run_config.json, epoch_metrics.csv, best_model.pt, last_model.pt, run_summary.json.

Example:
  python -u scripts/pipeline/train_baseline.py --model cbam_dae --mode electrode --epochs 6 --amp --run-id cbam_dae_electrode_s0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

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
from thesis_pipeline.data.ecg_dataset import PTBXLECGDataset  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata  # noqa: E402
from thesis_pipeline.data.splits import MANIFEST_INFO_FILE, select_split_metadata  # noqa: E402
from thesis_pipeline.evaluation.denoisers import BASELINE_TRAINABLE, build_baseline_module  # noqa: E402
from thesis_pipeline.experiment.baff_batching import count_ordered_batches, iter_ordered_batches  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import TRAIN_MODES, stage2_config_for  # noqa: E402
from thesis_pipeline.training.autocast_utils import autocast_context, build_grad_scaler  # noqa: E402
from thesis_pipeline.training.data_loading import TRAIN_SPLIT, PreparedTrainDataset, make_train_loader, train_batches  # noqa: E402
from thesis_pipeline.training.device import apply_determinism, resolve_device  # noqa: E402
from thesis_pipeline.training.loops import LoopConfig, evaluate_baseline_one_epoch  # noqa: E402
from thesis_pipeline.training.convergence import EarlyStopper, WarmupThenPlateau, out_of_time  # noqa: E402
from thesis_pipeline.training.trainer import batch_seed  # noqa: E402

VAL_SPLIT = "clean_val"
CHECKPOINT_METRIC = "val_rmse_mv"
MAX_CONSECUTIVE_SKIPS = 25


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def _save(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(BASELINE_TRAINABLE), required=True)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--mode", choices=list(TRAIN_MODES), required=True, help="Stage 2 corruption arm (mixed = union)")
    ap.add_argument("--epochs", type=int, default=40, help="Epoch cap (training normally ends by early stopping)")
    ap.add_argument("--early-stop-patience", type=int, default=5)
    ap.add_argument("--anneal-epochs", type=int, default=0,
                    help="With --resume: continue for this many epochs with a cosine LR decay to 1%% of the current LR "
                         "(final low-LR phase, early stopping off; same rule as train_stage2_to_stage7.py)")
    ap.add_argument("--max-hours", type=float, default=0.0, help="Time budget (0 = none); resumable with --resume")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="Cap training batches per epoch (0 = full clean_train)")
    ap.add_argument("--max-val-batches", type=int, default=0, help="Cap validation batches (0 = full clean_val)")
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--grad-clip-norm", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--resume", type=str, default=None, help="Resume from last_model.pt of the same run")
    ap.add_argument("--stage2-override", type=str, default=None,
                    help='JSON merged into the arm config (simulator component ablation)')
    return ap


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    args = build_arg_parser().parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        raise SystemExit("--batch-size and --epochs must be >= 1")
    base_seed = int(args.base_seed)
    apply_determinism(seed=base_seed, deterministic_algorithms=True)
    cfg, paths = load_config()
    settings = RuntimeSettings.from_config(cfg)
    stage2_config = stage2_config_for(cfg, args.mode)
    if args.stage2_override:
        import copy

        def _merge(a: dict, b: dict) -> dict:
            out = copy.deepcopy(a)
            for k, v in b.items():
                out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
            return out

        stage2_config = _merge(stage2_config, json.loads(args.stage2_override))
        print("stage2 override:", args.stage2_override, flush=True)
    device = resolve_device(args.device)

    run_dir = Path(args.output_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path, metrics_csv = run_dir / "best_model.pt", run_dir / "last_model.pt", run_dir / "epoch_metrics.csv"

    train_ds = PreparedTrainDataset(
        PTBXLECGDataset(split=TRAIN_SPLIT, paths=paths, cfg=cfg, fs_hz=int(args.fs), return_torch=True),
        fs_hz=float(args.fs), noise_pools_dir=paths.noise_pools_dir, settings=settings, mode=args.mode,
        stage2_config=stage2_config, base_seed=base_seed,
    )
    val_df = select_split_metadata(load_ptbxl_metadata(paths.ptbxl_database_csv), paths.splits_dir, VAL_SPLIT)
    graph = FailureAwarePhysioPipelineTorch(
        fs_hz=float(args.fs), noise_pools_dir=paths.noise_pools_dir, device=device, model_variant="m0", settings=settings
    )
    model, model_meta = build_baseline_module(args.model)
    model = model.to(device)
    with_rel = hasattr(model, "forward_with_reliability")
    w_lead, w_electrode = settings.loss_weights.reliability_lead, settings.loss_weights.reliability_electrode
    n_train_batches = (len(train_ds) + args.batch_size - 1) // args.batch_size
    if args.steps_per_epoch > 0:
        n_train_batches = min(n_train_batches, int(args.steps_per_epoch))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scheduler = WarmupThenPlateau(optimizer, int(args.warmup_steps))
    amp = bool(args.amp) and device.type == "cuda"
    scaler = build_grad_scaler(enabled=amp)

    history: list[dict[str, Any]] = []
    best_value, best_epoch, start_epoch = math.inf, -1, 0
    stopper = EarlyStopper(patience=int(args.early_stop_patience))
    if args.resume:
        payload = torch.load(Path(args.resume), map_location=device)
        if payload["model_type"] != args.model or payload["mode"] != args.mode:
            raise SystemExit("Resume checkpoint has a different model or corruption arm.")
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        if payload.get("scaler_state") and amp:
            scaler.load_state_dict(payload["scaler_state"])
        history, best_value, best_epoch = list(payload["history"]), float(payload["best_value"]), int(payload["best_epoch"])
        stopper = EarlyStopper.from_state(payload.get("early_stopper"), patience=int(args.early_stop_patience))
        start_epoch = int(payload["epoch"]) + 1
        if int(args.anneal_epochs) > 0:
            scheduler.begin_anneal(int(args.anneal_epochs))
            args.epochs = start_epoch + int(args.anneal_epochs)
            args.early_stop_patience = 0
        if start_epoch >= int(args.epochs):
            raise SystemExit(f"Checkpoint already finished epoch {start_epoch - 1}; nothing to resume.")
    else:
        _write_json(run_dir / "run_config.json", {
            "run_id": args.run_id, "model_type": args.model, **model_meta, "args": vars(args), "base_seed": base_seed,
            "n_parameters": int(sum(p.numel() for p in model.parameters())), "mode": args.mode,
            "train_split": TRAIN_SPLIT, "val_split": VAL_SPLIT, "stage2_config": stage2_config,
            "runtime_settings": settings.to_dict(), "checkpoint_metric": CHECKPOINT_METRIC,
            "split_manifests": json.loads((paths.splits_dir / MANIFEST_INFO_FILE).read_text(encoding="utf-8")),
            "device": str(device), "torch": torch.__version__,
        })

    # Validation always on the arm the model is trained on; for the mixed arm the mixed corruption itself.
    loop_cfg = LoopConfig(grad_clip_norm=0.0, amp_enabled=False, amp_dtype=torch.float16, fs_hz=float(args.fs),
                          include_validation_advanced_metrics=False)
    n_val_batches = count_ordered_batches(len(val_df), args.batch_size, args.max_val_batches)
    with (run_dir / "train.log").open("a", encoding="utf-8") as flog:
        flog.write(f"run_id={args.run_id} model={args.model} mode={args.mode} seed={base_seed} amp={amp} device={device}\n")
        print(f"run_id={args.run_id} model={args.model} mode={args.mode} seed={base_seed} amp={amp} device={device} "
              f"| {n_train_batches} batches/epoch, {n_val_batches} val batches", flush=True)
        stop_reason = "max_epochs"
        t_start = time.perf_counter()
        for epoch in range(start_epoch, int(args.epochs)):
            t0 = time.perf_counter()
            model.train()
            loader = make_train_loader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers,
                                       base_seed=base_seed, epoch=epoch, pin_memory=device.type == "cuda")
            sse_mv, n_mv, loss_sum, n_steps, n_skipped, consecutive = 0.0, 0, 0.0, 0, 0, 0
            for batch in train_batches(loader, base_seed=base_seed, epoch=epoch, mode=args.mode,
                                       stage2_config=stage2_config, max_steps=int(args.steps_per_epoch)):
                with torch.no_grad():
                    if "prepared" in batch:  # computed in DataLoader workers (identical values, parallel)
                        clean_mv, _, clean_norm, stage3, offset, scale, gt = graph.prepared_to_device(batch["prepared"])
                    else:
                        clean_mv, _, clean_norm, stage3, offset, scale, gt = graph._stage2_stage3(
                            batch["clean_ecg"].to(device), args.mode, batch_seed(batch), stage2_config,
                            noise_split=batch["noise_split"], return_gt=True,
                        )
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, enabled=amp, dtype=torch.float16):
                    if with_rel:
                        pred, lead_logits, electrode_logits = model.forward_with_reliability(stage3)
                    else:
                        pred = model(stage3)
                loss = torch.mean((pred.float() - clean_norm) ** 2)
                if with_rel:
                    loss = loss + w_lead * torch.nn.functional.binary_cross_entropy_with_logits(lead_logits.float(), gt["lead"])
                    mask = gt["electrode_mask"]
                    if bool(mask.any().item()):
                        loss = loss + w_electrode * torch.nn.functional.binary_cross_entropy_with_logits(
                            electrode_logits.float()[mask], gt["electrode"][mask])
                if not bool(torch.isfinite(loss)):
                    n_skipped += 1
                    consecutive += 1
                    if consecutive >= MAX_CONSECUTIVE_SKIPS:
                        raise RuntimeError(f"Training diverged: {consecutive} consecutive non-finite losses (epoch {epoch}).")
                    continue
                consecutive = 0
                if amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm))
                if amp:
                    scale_before = float(scaler.get_scale())
                    scaler.step(optimizer)
                    scaler.update()
                    stepped = float(scaler.get_scale()) >= scale_before
                else:
                    optimizer.step()
                    stepped = True
                if stepped:
                    scheduler.step()
                err = (pred.detach().float() * scale + offset - clean_mv).double()
                sse_mv += float(torch.sum(err * err))
                n_mv += int(err.numel())
                loss_sum += float(loss.detach())
                n_steps += 1
                if n_steps % 100 == 0:  # progress line: speed and minutes left in the epoch (the notebook watchdog relies on it)
                    sec = (time.perf_counter() - t0) / n_steps
                    print(f"Epoch {epoch + 1}/{args.epochs} Step {n_steps}/{n_train_batches} | loss={loss_sum / n_steps:.4f} | "
                          f"lr={optimizer.param_groups[0]['lr']:.2e} | {sec:.2f} s/step | ETA epoch "
                          f"{sec * (n_train_batches - n_steps) / 60:.1f} min", flush=True)
            if n_steps == 0:
                raise RuntimeError("All training batches were non-finite.")
            model.eval()
            print(f"[val] Epoch {epoch + 1}/{args.epochs} started ({n_val_batches} steps)", flush=True)
            val = evaluate_baseline_one_epoch(
                runtime_graph=graph,
                denoiser=lambda x: model(x).float(),
                batches=iter_ordered_batches(val_df, split_name=VAL_SPLIT, ptbxl_root=paths.ptbxl_root, fs=int(args.fs),
                                             batch_size=int(args.batch_size), base_seed=base_seed, mode=args.mode,
                                             stage2_config=stage2_config, max_batches=int(args.max_val_batches)),
                loop_cfg=loop_cfg,
                eval_mode=args.mode,
            )
            lr_used = float(optimizer.param_groups[0]["lr"])
            scheduler.epoch_end(float(val["rmse_mv"]))
            row = {"epoch": epoch, "lr": lr_used, "epoch_seconds": time.perf_counter() - t0,
                   "train_loss_mse": loss_sum / n_steps, "train_rmse_mv": math.sqrt(sse_mv / max(1, n_mv)),
                   "train_skipped_batches": float(n_skipped)}
            row.update({f"val_{k}": float(v) for k, v in val.items() if isinstance(v, (int, float))})
            history.append(row)
            pd.DataFrame(history).to_csv(metrics_csv, index=False)
            improved = math.isfinite(row[CHECKPOINT_METRIC]) and row[CHECKPOINT_METRIC] < best_value
            if improved:
                best_value, best_epoch = float(row[CHECKPOINT_METRIC]), epoch
            should_stop = int(args.early_stop_patience) > 0 and stopper.update(float(row[CHECKPOINT_METRIC]))
            payload = {
                "arch": model_meta["arch"], "model_type": args.model, **model_meta, "mode": args.mode, "epoch": epoch,
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict() if amp else None,
                "history": history, "best_value": best_value, "best_epoch": best_epoch,
                "early_stopper": stopper.state_dict(),
                "runtime_settings": settings.to_dict(), "base_seed": base_seed,
            }
            if improved:
                _save(best_path, payload)
            _save(last_path, payload)
            msg = (f"Epoch {epoch + 1}/{args.epochs} | train_rmse_mv={row['train_rmse_mv']:.4f} | "
                   f"val_rmse_mv={row['val_rmse_mv']:.4f} val_pcc={row['val_pcc']:.4f} | skipped={n_skipped} | "
                   f"lr={row['lr']:.2e} | {row['epoch_seconds'] / 60:.1f} min" + (" | *best*" if improved else ""))
            print(msg, flush=True)
            flog.write(msg + "\n")
            flog.flush()
            if should_stop:
                stop_reason = "early_stopping"
                print(f"Early stopping: no >0.2% val improvement for {stopper.patience} epochs (best epoch {best_epoch + 1}).", flush=True)
                break
            if int(args.anneal_epochs) > 0 and epoch + 1 >= int(args.epochs):
                stop_reason = "anneal_tail"
            if epoch + 1 < int(args.epochs) and out_of_time(time.perf_counter() - t_start, row["epoch_seconds"], float(args.max_hours)):
                stop_reason = "time_budget"
                print(f"Time budget of {args.max_hours} h reached after epoch {epoch + 1}: NOT converged; resume with --resume.", flush=True)
                break

    summary = {"run_id": args.run_id, "model_type": args.model, "mode": args.mode, "train_arm": args.mode,
               "base_seed": base_seed, "epochs_completed": len(history), "stop_reason": stop_reason,
               "converged": stop_reason in ("early_stopping", "anneal_tail"), "checkpoint_metric": CHECKPOINT_METRIC,
               "best_epoch": best_epoch, "best_val_rmse_mv": best_value,
               "checkpoint": str(best_path.resolve()) if best_path.exists() else str(last_path.resolve()),
               "metrics_csv": str(metrics_csv.resolve()), "run_dir": str(run_dir.resolve())}
    _write_json(run_dir / "run_summary.json", summary)
    print(f"RUN_SUMMARY_JSON={json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()

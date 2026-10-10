"""Train the multi-lead 1D U-Net CONTROL baseline under exactly the proposed model's protocol.

Identical to train_stage2_to_stage7.py in everything except the network: frozen clean_train / clean_val manifests,
Stage 2 corruption with the split-matched NSTDB segment and per-record seeds, device filter, reference-free Stage 3
normalization, checkpoint = lowest validation RMSE in mV, exact resume. Loss: MSE in Stage 3 space (the baseline's
own standard loss).

Outputs: outputs/runs/<run_id>/ with run_config.json, epoch_metrics.csv, best_model.pt, last_model.pt, run_summary.json.
Evaluate with:  eval_stage2_to_stage7.py --model-type unet12 --baseline-weights <best_model.pt> --mode <arm> ...

Example:
  python -u scripts/pipeline/train_unet12.py --mode electrode --epochs 10 --batch-size 8 --amp --run-id unet12_electrode_s0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pandas as pd  # noqa: E402
import torch  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from sota_baselines.unet12.model import DEFAULT_WIDTHS, UNet12  # noqa: E402
from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ecg_dataset import PTBXLECGDataset  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata  # noqa: E402
from thesis_pipeline.data.splits import MANIFEST_INFO_FILE, select_split_metadata  # noqa: E402
from thesis_pipeline.experiment.baff_batching import count_ordered_batches, iter_ordered_batches  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import STAGE2_MODES  # noqa: E402
from thesis_pipeline.training.autocast_utils import autocast_context, build_grad_scaler  # noqa: E402
from thesis_pipeline.training.data_loading import TRAIN_SPLIT, make_train_loader, train_batches  # noqa: E402
from thesis_pipeline.training.device import apply_determinism, resolve_device  # noqa: E402
from thesis_pipeline.training.loops import LoopConfig, evaluate_baseline_one_epoch  # noqa: E402
from thesis_pipeline.training.trainer import batch_seed  # noqa: E402

VAL_SPLIT = "clean_val"
CHECKPOINT_METRIC = "val_rmse_mv"


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def _save(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--mode", choices=list(STAGE2_MODES), default="electrode", help="Stage 2 corruption arm")
    ap.add_argument("--widths", type=int, nargs="+", default=list(DEFAULT_WIDTHS))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="Cap training batches per epoch (0 = full clean_train)")
    ap.add_argument("--max-val-batches", type=int, default=0, help="Cap validation batches (0 = full clean_val)")
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None, help="Alias for --base-seed")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--scheduler-gamma", type=float, default=0.98)
    ap.add_argument("--grad-clip-norm", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--output-dir", type=str, default=None)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--metrics-json", type=str, default=None)
    ap.add_argument("--resume", type=str, default=None, help="Resume from last_model.pt of the same run")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        raise SystemExit("--batch-size and --epochs must be >= 1")
    base_seed = int(args.base_seed if args.seed is None else args.seed)
    apply_determinism(seed=base_seed, deterministic_algorithms=True)
    cfg, paths = load_config()
    settings = RuntimeSettings.from_config(cfg)
    stage2_config = cfg["corruption"][args.mode]
    device = resolve_device(args.device)

    run_id = args.run_id or f"{datetime.now():%Y%m%d_%H%M%S}_unet12_{args.mode}_s{base_seed}"
    run_dir = (Path(args.output_dir) if args.output_dir else paths.outputs_dir / "runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path, metrics_csv = run_dir / "best_model.pt", run_dir / "last_model.pt", run_dir / "epoch_metrics.csv"

    train_ds = PTBXLECGDataset(split=TRAIN_SPLIT, paths=paths, cfg=cfg, fs_hz=int(args.fs), return_torch=True)
    val_df = select_split_metadata(load_ptbxl_metadata(paths.ptbxl_database_csv), paths.splits_dir, VAL_SPLIT)
    # Only Stage 2 + device filter + Stage 3 of the runtime are used (identical inputs/targets to the proposed model).
    graph = FailureAwarePhysioPipelineTorch(
        fs_hz=float(args.fs), noise_pools_dir=paths.noise_pools_dir, device=device, model_variant="m0", settings=settings
    )
    widths = tuple(int(w) for w in args.widths)
    model = UNet12(widths=widths).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=float(args.scheduler_gamma))
    amp = bool(args.amp) and device.type == "cuda"
    scaler = build_grad_scaler(enabled=amp)

    history: list[dict[str, Any]] = []
    best_value, best_epoch, start_epoch = math.inf, -1, 0
    if args.resume:
        payload = torch.load(Path(args.resume), map_location=device)
        if tuple(payload["widths"]) != widths or payload["mode"] != args.mode:
            raise SystemExit("Resume checkpoint has different widths or corruption arm.")
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        if payload.get("scaler_state") and amp:
            scaler.load_state_dict(payload["scaler_state"])
        history, best_value, best_epoch = list(payload["history"]), float(payload["best_value"]), int(payload["best_epoch"])
        start_epoch = int(payload["epoch"]) + 1
        if start_epoch >= int(args.epochs):
            raise SystemExit(f"Checkpoint already finished epoch {start_epoch - 1}; nothing to resume.")
    else:
        _write_json(run_dir / "run_config.json", {
            "run_id": run_id, "model": "unet12", "widths": list(widths), "args": vars(args), "base_seed": base_seed,
            "n_parameters": int(sum(p.numel() for p in model.parameters())), "mode": args.mode,
            "train_split": TRAIN_SPLIT, "val_split": VAL_SPLIT, "stage2_config": stage2_config,
            "runtime_settings": settings.to_dict(), "checkpoint_metric": CHECKPOINT_METRIC,
            "split_manifests": json.loads((paths.splits_dir / MANIFEST_INFO_FILE).read_text(encoding="utf-8")),
            "device": str(device), "torch": torch.__version__,
        })

    loop_cfg = LoopConfig(grad_clip_norm=0.0, amp_enabled=False, amp_dtype=torch.float16, fs_hz=float(args.fs),
                          include_validation_advanced_metrics=False)
    n_val_batches = count_ordered_batches(len(val_df), args.batch_size, args.max_val_batches)
    with (run_dir / "train.log").open("a", encoding="utf-8") as flog:
        for epoch in range(start_epoch, int(args.epochs)):
            t0 = time.perf_counter()
            model.train()
            loader = make_train_loader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers,
                                       base_seed=base_seed, epoch=epoch, pin_memory=device.type == "cuda")
            sse_mv, n_mv, loss_sum, n_steps = 0.0, 0, 0.0, 0
            for batch in train_batches(loader, base_seed=base_seed, epoch=epoch, mode=args.mode,
                                       stage2_config=stage2_config, max_steps=int(args.steps_per_epoch)):
                with torch.no_grad():
                    clean_mv, _, clean_norm, stage3, offset, scale = graph._stage2_stage3(
                        batch["clean_ecg"].to(device), args.mode, batch_seed(batch), stage2_config,
                        noise_split=batch["noise_split"],
                    )
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, enabled=amp, dtype=torch.float16):
                    pred = model(stage3)
                    loss = torch.mean((pred.float() - clean_norm) ** 2)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Non-finite U-Net loss at epoch {epoch}")
                if amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm))
                if amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                err = (pred.detach().float() * scale + offset - clean_mv).double()
                sse_mv += float(torch.sum(err * err))
                n_mv += int(err.numel())
                loss_sum += float(loss.detach())
                n_steps += 1
            model.eval()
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
            scheduler.step()
            row = {"epoch": epoch, "lr": lr_used, "epoch_seconds": time.perf_counter() - t0,
                   "train_loss_mse": loss_sum / max(1, n_steps), "train_rmse_mv": math.sqrt(sse_mv / max(1, n_mv))}
            row.update({f"val_{k}": float(v) for k, v in val.items() if isinstance(v, (int, float))})
            history.append(row)
            pd.DataFrame(history).to_csv(metrics_csv, index=False)
            improved = math.isfinite(row[CHECKPOINT_METRIC]) and row[CHECKPOINT_METRIC] < best_value
            if improved:
                best_value, best_epoch = float(row[CHECKPOINT_METRIC]), epoch
            payload = {
                "arch": "UNet12", "widths": list(widths), "mode": args.mode, "epoch": epoch,
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict() if amp else None,
                "history": history, "best_value": best_value, "best_epoch": best_epoch,
                "runtime_settings": settings.to_dict(), "base_seed": base_seed,
            }
            if improved:
                _save(best_path, payload)
            _save(last_path, payload)
            msg = (f"Epoch {epoch + 1}/{args.epochs} | train_rmse_mv={row['train_rmse_mv']:.4f} | "
                   f"val_rmse_mv={row['val_rmse_mv']:.4f} val_pcc={row['val_pcc']:.4f} | "
                   f"{n_steps} steps/{n_val_batches} val batches | {row['epoch_seconds'] / 60:.1f} min" + (" | *best*" if improved else ""))
            print(msg, flush=True)
            flog.write(msg + "\n")
            flog.flush()

    summary = {"run_id": run_id, "model": "unet12", "mode": args.mode, "base_seed": base_seed,
               "epochs_completed": len(history), "checkpoint_metric": CHECKPOINT_METRIC, "best_epoch": best_epoch,
               "best_val_rmse_mv": best_value, "checkpoint": str(best_path.resolve()) if best_path.exists() else str(last_path.resolve()),
               "metrics_csv": str(metrics_csv.resolve()), "run_dir": str(run_dir.resolve())}
    _write_json(run_dir / "run_summary.json", summary)
    if args.metrics_json:
        Path(args.metrics_json).parent.mkdir(parents=True, exist_ok=True)
        _write_json(Path(args.metrics_json), summary)
    print(f"RUN_SUMMARY_JSON={json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()

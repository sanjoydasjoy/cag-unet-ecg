"""
Convergence experiment: train M0, M1, M2 sequentially under identical conditions.

Runs scripts/pipeline/train_stage2_to_stage7.py three times (subprocess isolation) with the same
seed, optimizer hyperparameters, baseline corruption arm, splits, and batch size.

Writes per-variant epoch CSVs (existing train script) plus a cross-variant summary table.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "pipeline" / "train_stage2_to_stage7.py"
VARIANTS = ("m0", "m1", "m2")


def _env() -> dict[str, str]:
    env = os.environ.copy()
    prev = env.get("PYTHONPATH", "")
    src = str(SRC_DIR)
    env["PYTHONPATH"] = src if not prev else f"{src}{os.pathsep}{prev}"
    return env


def run_command(cmd: list[str], *, dry_run: bool = False) -> None:
    print(f"\n[CONVERGENCE] {' '.join(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT), env=_env())


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Expected JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_epoch_metrics(csv_path: Path) -> dict[str, Any]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Epoch metrics CSV not found: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No epoch rows in {csv_path}")

    def col(name: str) -> list[float]:
        return [float(r[name]) for r in rows]

    val_rmse = col("val_rmse")
    val_pcc = col("val_pcc")
    val_prd = col("val_prd")
    last = rows[-1]

    best_rmse_epoch = int(rows[val_rmse.index(min(val_rmse))]["epoch"])
    best_pcc_epoch = int(rows[val_pcc.index(max(val_pcc))]["epoch"])
    best_prd_epoch = int(rows[val_prd.index(min(val_prd))]["epoch"])

    return {
        "epochs_completed": len(rows),
        "best_val_rmse": min(val_rmse),
        "best_val_pcc": max(val_pcc),
        "best_val_prd": min(val_prd),
        "best_val_rmse_epoch": best_rmse_epoch,
        "best_val_pcc_epoch": best_pcc_epoch,
        "best_val_prd_epoch": best_prd_epoch,
        "final_val_rmse": float(last["val_rmse"]),
        "final_val_pcc": float(last["val_pcc"]),
        "final_val_prd": float(last["val_prd"]),
        "final_train_loss_total": float(last["train_loss_total"]),
        "final_val_loss_total": float(last["val_loss_total"]),
        "metrics_csv": str(csv_path.resolve()),
    }


def build_summary_row(variant: str, summary: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_variant": variant,
        "encoder_input_channels": manifest.get("config_snapshot", {}).get("encoder_input_channels"),
        "best_epoch_val_rmse": summary["best_val_rmse_epoch"],
        "best_val_rmse": summary["best_val_rmse"],
        "best_val_pcc": summary["best_val_pcc"],
        "best_val_prd": summary["best_val_prd"],
        "best_epoch_val_pcc": summary["best_val_pcc_epoch"],
        "best_epoch_val_prd": summary["best_val_prd_epoch"],
        "final_val_rmse": summary["final_val_rmse"],
        "final_val_pcc": summary["final_val_pcc"],
        "final_val_prd": summary["final_val_prd"],
        "final_train_loss_total": summary["final_train_loss_total"],
        "final_val_loss_total": summary["final_val_loss_total"],
        "checkpoint": manifest.get("checkpoint"),
        "metrics_csv": summary["metrics_csv"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="M0/M1/M2 convergence experiment (baseline arm)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["baseline", "latent"], default="baseline")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--steps-per-epoch", type=int, default=50)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--scheduler-step-size", type=int, default=1)
    ap.add_argument("--scheduler-gamma", type=float, default=0.98)
    ap.add_argument("--grad-clip-norm", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--full-dataset-epoch", action="store_true", help="Use full DataLoader traversal in train script")
    ap.add_argument("--output-root", type=str, default=None)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, 2 steps per variant")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-train", action="store_true", help="Only rebuild summary from existing runs")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = 1
        args.steps_per_epoch = 2

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.output_root)
        if args.output_root
        else PROJECT_ROOT / "outputs" / "convergence_experiments" / timestamp
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = output_dir / "checkpoints"
    summary_dir = output_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    metrics_layout = PROJECT_ROOT / "outputs" / "stage2" / "metrics"

    python = sys.executable
    train_common = [
        python,
        str(TRAIN_SCRIPT),
        "--seed",
        str(args.seed),
        "--mode",
        str(args.mode),
        "--fs",
        str(args.fs),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--steps-per-epoch",
        str(args.steps_per_epoch),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--scheduler-step-size",
        str(args.scheduler_step_size),
        "--scheduler-gamma",
        str(args.scheduler_gamma),
        "--grad-clip-norm",
        str(args.grad_clip_norm),
        "--device",
        str(args.device),
    ]
    if args.full_dataset_epoch:
        train_common.append("--full-dataset-epoch")

    print("=" * 60)
    print(" CONVERGENCE — M0 / M1 / M2 (identical conditions) ")
    print("=" * 60)
    print(f"output_dir={output_dir}")
    print(
        f"seed={args.seed} mode={args.mode} epochs={args.epochs} "
        f"batch_size={args.batch_size} steps_per_epoch={args.steps_per_epoch} lr={args.lr}"
    )

    variant_summaries: list[dict[str, Any]] = []

    for variant in VARIANTS:
        run_id = f"conv_{variant}_{args.mode}_s{args.seed}"
        ckpt_dir = ckpt_root / run_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        train_metrics_json = output_dir / "metrics" / f"train_{variant}.json"
        train_metrics_json.parent.mkdir(parents=True, exist_ok=True)
        epoch_csv = metrics_layout / f"{run_id}_epoch_metrics.csv"

        if not args.skip_train:
            train_cmd = [
                *train_common,
                "--model-variant",
                variant,
                "--run-id",
                run_id,
                "--checkpoint-dir",
                str(ckpt_dir),
                "--metrics-json",
                str(train_metrics_json),
            ]
            print(f"\n>>> TRAIN variant={variant.upper()} <<<")
            run_command(train_cmd, dry_run=bool(args.dry_run))

        if args.dry_run:
            continue

        manifest_path = ckpt_dir / "run_manifest.json"
        manifest = read_json(manifest_path)
        summary = summarize_epoch_metrics(epoch_csv)
        row = build_summary_row(variant, summary, manifest)
        variant_summaries.append(row)

    if args.dry_run:
        print("\n[CONVERGENCE] dry-run complete.")
        return

    df = pd.DataFrame(variant_summaries)
    summary_csv = summary_dir / "convergence_summary.csv"
    summary_json = summary_dir / "convergence_summary.json"
    df.to_csv(summary_csv, index=False)
    protocol = {
        "experiment": "convergence_m0_m1_m2",
        "timestamp": timestamp,
        "seed": int(args.seed),
        "mode": str(args.mode),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "steps_per_epoch": int(args.steps_per_epoch),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "scheduler_step_size": int(args.scheduler_step_size),
        "scheduler_gamma": float(args.scheduler_gamma),
        "grad_clip_norm": float(args.grad_clip_norm),
        "variants": list(VARIANTS),
        "summary_csv": str(summary_csv.resolve()),
        "per_variant": variant_summaries,
    }
    summary_json.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    display_cols = [
        "model_variant",
        "best_val_rmse",
        "best_val_pcc",
        "best_val_prd",
        "final_val_rmse",
        "final_val_pcc",
        "final_val_prd",
    ]
    print("\n" + "=" * 60)
    print(" CONVERGENCE SUMMARY (validation) ")
    print("=" * 60)
    print(df[display_cols].to_string(index=False))
    print(f"\n[SUCCESS] summary_csv={summary_csv.resolve()}")
    print(f"[SUCCESS] summary_json={summary_json.resolve()}")


if __name__ == "__main__":
    main()

"""
Bipartite Acquisition-Failure Framework (BAFF) 2x2 Matrix Runner
==================================================================
Executes the Stage 2 BAFF benchmarking protocol: train on each corruption arm,
then evaluate all four train/eval arm combinations with fixed seeds and automated logging.

Train arms: baseline (factorized), latent (coupled acquisition failure)
Eval arms:  same vocabulary (domain shift when train_arm != eval_arm)

Outputs under outputs/baff_results/<timestamp>/:
  - checkpoints/baff_train_{arm}/best_model.pt, run_manifest.json
  - metrics/metrics_train_{train}_eval_{eval}.json
  - baff_generalization_matrix.csv
  - baff_protocol_manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "pipeline" / "train_stage2_to_stage7.py"
EVAL_SCRIPT = PROJECT_ROOT / "scripts" / "pipeline" / "eval_stage2_to_stage7.py"

ARMS = ("baseline", "latent")


def _env() -> dict[str, str]:
    env = os.environ.copy()
    prev = env.get("PYTHONPATH", "")
    src = str(SRC_DIR)
    env["PYTHONPATH"] = src if not prev else f"{src}{os.pathsep}{prev}"
    return env


def run_command(cmd: list[str], *, dry_run: bool = False) -> None:
    print(f"\n[BAFF] {' '.join(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT), env=_env())


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Expected JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def compute_generalization_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Append per-train-arm RMSE (mV) gap: cross-domain minus in-domain."""
    gaps: list[dict[str, object]] = []
    for train_arm in ARMS:
        label = train_arm.capitalize()
        in_row = df[(df["train_arm"] == label) & (df["eval_arm"] == label)]
        if in_row.empty:
            continue
        in_rmse = float(in_row["rmse_mv"].iloc[0])
        for eval_arm in ARMS:
            eval_label = eval_arm.capitalize()
            cross_row = df[(df["train_arm"] == label) & (df["eval_arm"] == eval_label)]
            if cross_row.empty:
                continue
            rmse = float(cross_row["rmse_mv"].iloc[0])
            domain = str(cross_row["domain_shift"].iloc[0])
            gaps.append(
                {
                    "train_arm": label,
                    "eval_arm": eval_label,
                    "domain_shift": domain,
                    "rmse_mv": rmse,
                    "rmse_gap_vs_in_domain": rmse - in_rmse if domain == "Cross-Domain" else 0.0,
                }
            )
    return pd.DataFrame(gaps)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run BAFF 2x2 train/eval corruption matrix")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-root", type=str, default=None, help="Defaults to outputs/baff_results/<timestamp>")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = full clean_train epoch")
    ap.add_argument("--eval-steps", type=int, default=0, help="0 = whole eval split")
    ap.add_argument("--max-val-batches", type=int, default=0, help="Cap training-time validation batches (0 = all)")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--model-variant", choices=["m0", "m1", "m2"], default="m2")
    ap.add_argument("--eval-split", choices=["val", "test"], default="test")
    ap.add_argument("--smoke", action="store_true", help="Minimal steps/epochs for pipeline verification")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    ap.add_argument("--skip-train", action="store_true", help="Reuse existing checkpoints under output-root")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = 1
        args.steps_per_epoch = 2
        args.eval_steps = 2
        args.max_val_batches = 2

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_root) if args.output_root else PROJECT_ROOT / "outputs" / "baff_results" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = output_dir / "checkpoints"
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    python = sys.executable
    train_common = [
        python,
        str(TRAIN_SCRIPT),
        "--seed",
        str(args.seed),
        "--fs",
        str(args.fs),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--steps-per-epoch",
        str(args.steps_per_epoch),
        "--max-val-batches",
        str(args.max_val_batches),
        "--device",
        str(args.device),
        "--model-variant",
        str(args.model_variant),
    ]

    print("=" * 60)
    print(" BAFF 2x2 — Bipartite Acquisition-Failure Framework ")
    print("=" * 60)
    print(f"output_dir={output_dir}")
    print(f"seed={args.seed} eval_split={args.eval_split} smoke={args.smoke}")

    checkpoints: dict[str, Path] = {}

    if not args.skip_train:
        for train_arm in ARMS:
            print(f"\n>>> PHASE 1: TRAIN arm={train_arm.upper()} <<<")
            ckpt_dir = ckpt_root / f"baff_train_{train_arm}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            train_metrics_json = metrics_dir / f"train_metrics_{train_arm}.json"
            train_cmd = [
                *train_common,
                "--mode",
                train_arm,
                "--checkpoint-dir",
                str(ckpt_dir),
                "--run-id",
                f"baff_train_{train_arm}",
                "--output-dir",
                str(output_dir / "runs"),
                "--metrics-json",
                str(train_metrics_json),
            ]
            run_command(train_cmd, dry_run=bool(args.dry_run))
            manifest_path = ckpt_dir / "run_manifest.json"
            if not args.dry_run:
                manifest = read_json(manifest_path)
                checkpoints[train_arm] = Path(manifest["checkpoint"])
            else:
                checkpoints[train_arm] = ckpt_dir / "best_model.pt"
    else:
        for train_arm in ARMS:
            ckpt_dir = ckpt_root / f"baff_train_{train_arm}"
            manifest_path = ckpt_dir / "run_manifest.json"
            if manifest_path.exists():
                checkpoints[train_arm] = Path(read_json(manifest_path)["checkpoint"])
            else:
                checkpoints[train_arm] = ckpt_dir / "best_model.pt"

    results: list[dict[str, object]] = []

    for train_arm in ARMS:
        for eval_arm in ARMS:
            print(f"\n>>> PHASE 2: EVAL train={train_arm.upper()} eval={eval_arm.upper()} <<<")
            metrics_out = metrics_dir / f"metrics_train_{train_arm}_eval_{eval_arm}.json"
            eval_cmd = [
                python,
                str(EVAL_SCRIPT),
                "--checkpoint",
                str(checkpoints[train_arm]),
                "--train-arm",
                train_arm,
                "--mode",
                eval_arm,
                "--seed",
                str(args.seed),
                "--fs",
                str(args.fs),
                "--batch-size",
                str(args.batch_size),
                "--eval-steps",
                str(args.eval_steps),
                "--split",
                str(args.eval_split),
                "--device",
                str(args.device),
                "--model-variant",
                str(args.model_variant),
                "--metrics-output",
                str(metrics_out),
            ]
            run_command(eval_cmd, dry_run=bool(args.dry_run))
            if args.dry_run:
                continue
            m = read_json(metrics_out)
            results.append(
                {
                    "train_arm": train_arm.capitalize(),
                    "eval_arm": eval_arm.capitalize(),
                    "domain_shift": "In-Domain" if train_arm == eval_arm else "Cross-Domain",
                    "rmse_mv": m.get("rmse_mv"),
                    "pcc": m.get("pcc"),
                    "prd": m.get("prd"),
                    "loss_total": m.get("loss_total"),
                    "split": m.get("split"),
                    "base_seed": m.get("base_seed"),
                    "checkpoint": m.get("checkpoint"),
                }
            )

    if args.dry_run:
        print("\n[BAFF] dry-run complete (no artifacts written).")
        return

    df = pd.DataFrame(results)
    gap_df = compute_generalization_gaps(df)

    csv_path = output_dir / "baff_generalization_matrix.csv"
    df.to_csv(csv_path, index=False)
    gap_csv = output_dir / "baff_generalization_gaps.csv"
    gap_df.to_csv(gap_csv, index=False)

    protocol_manifest = {
        "protocol": "BAFF",
        "version": "1.0",
        "timestamp": timestamp,
        "base_seed": int(args.seed),
        "eval_split": str(args.eval_split),
        "epochs": int(args.epochs),
        "steps_per_epoch": int(args.steps_per_epoch),
        "eval_steps": int(args.eval_steps),
        "model_variant": str(args.model_variant),
        "smoke": bool(args.smoke),
        "matrix_csv": str(csv_path.resolve()),
        "gaps_csv": str(gap_csv.resolve()),
        "cells": results,
    }
    manifest_path = output_dir / "baff_protocol_manifest.json"
    manifest_path.write_text(json.dumps(protocol_manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(" BAFF MATRIX COMPLETE ")
    print("=" * 60)
    print(df.to_string(index=False))
    if not gap_df.empty:
        print("\nGeneralization gaps (RMSE delta vs in-domain):")
        print(gap_df.to_string(index=False))
        for train_arm in ARMS:
            label = train_arm.capitalize()
            sub = gap_df[(gap_df["train_arm"] == label) & (gap_df["domain_shift"] == "Cross-Domain")]
            for _, row in sub.iterrows():
                print(
                    f"  {label} -> {row['eval_arm']}: "
                    f"{float(row['rmse_gap_vs_in_domain']):+.6f} mV RMSE vs in-domain"
                )
    print(f"\n[SUCCESS] matrix={csv_path}")
    print(f"[SUCCESS] gaps={gap_csv}")
    print(f"[SUCCESS] manifest={manifest_path}")


if __name__ == "__main__":
    main()

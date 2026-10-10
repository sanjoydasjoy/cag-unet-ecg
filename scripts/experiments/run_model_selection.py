"""Model selection (RESEARCH_LOCK Section 4, "Model selection protocol", step A) - run BEFORE any test-set evaluation.

For each candidate (backbone, width) the proposed configuration (M2 + reliability head, electrode arm) is trained with
identical data, seed and schedule, then scored on VALIDATION data only:
  primary    best validation RMSE (mV), clean_val, electrode arm (from training)
  secondary  validation RMSE (mV), clean_val, additive arm (robustness across noise models)
  sanity     real-input inference on realnoise_dev (tuning set): all reconstructions finite
Pre-registered rule: lowest primary RMSE wins; if a candidate with FEWER parameters is within 2 % of the winner's primary
RMSE, the smaller one is chosen. realnoise_test / clean_test are never touched here.

Outputs: outputs/model_selection/<timestamp>/selection.json, selection.md and one run folder per candidate.
After selection, freeze the winner in configs/default.yaml (model.backbone, model.d_model) and log it in RESEARCH_LOCK.md.

Example (Kaggle):
  python -u scripts/experiments/run_model_selection.py --epochs 3 --batch-size 8 --amp --num-workers 2
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TRAIN = PROJECT_ROOT / "scripts" / "pipeline" / "train_stage2_to_stage7.py"
EVAL = PROJECT_ROOT / "scripts" / "pipeline" / "eval_stage2_to_stage7.py"
INFER = PROJECT_ROOT / "scripts" / "pipeline" / "infer_real.py"
DEFAULT_CANDIDATES = ("v1:128", "v2:128", "v2:192", "v2:256")
PARSIMONY_TOLERANCE = 0.02


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _run(cmd: list[str], dry_run: bool) -> None:
    print("$ " + " ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=_env(), check=True)


def parameter_count(backbone: str, width: int, variant: str, reliability: bool) -> int:
    import torch

    from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch, build_reconstruction_head
    from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings

    settings = dataclasses.replace(RuntimeSettings(), backbone=backbone, d_model=width, reliability_head=reliability)
    graph = FailureAwarePhysioPipelineTorch(
        fs_hz=500.0, noise_pools_dir=PROJECT_ROOT / "data" / "noise_pools", device=torch.device("cpu"),
        model_variant=variant, settings=settings,
    )
    modules = (graph.stage4_model, graph.encoder, build_reconstruction_head(settings, variant))
    return int(sum(p.numel() for m in modules for p in m.parameters()))


def select(rows: list[dict]) -> dict:
    """Apply the pre-registered rule to completed candidate rows."""
    valid = [r for r in rows if r.get("primary_val_rmse_mv") is not None and r.get("real_input_finite", False)]
    if not valid:
        raise RuntimeError("No valid candidate (all failed or produced non-finite real-input reconstructions).")
    best = min(valid, key=lambda r: r["primary_val_rmse_mv"])
    close = [r for r in valid if r["primary_val_rmse_mv"] <= best["primary_val_rmse_mv"] * (1 + PARSIMONY_TOLERANCE)]
    chosen = min(close, key=lambda r: (r["n_parameters"], r["primary_val_rmse_mv"]))
    return {"best_by_rmse": best["candidate"], "chosen": chosen["candidate"], "rule": (
        f"lowest primary RMSE; a smaller model within {PARSIMONY_TOLERANCE:.0%} of it is preferred")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", nargs="+", default=list(DEFAULT_CANDIDATES), help="backbone:width, e.g. v2:192")
    ap.add_argument("--model-variant", choices=["m0", "m1", "m2"], default="m2")
    ap.add_argument("--no-reliability-head", action="store_true", help="Select without the reliability head")
    ap.add_argument("--mode", default="electrode", help="Training/primary corruption arm")
    ap.add_argument("--secondary-mode", default="baseline", help="Second validation arm (robustness)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--steps-per-epoch", type=int, default=0)
    ap.add_argument("--max-val-batches", type=int, default=0)
    ap.add_argument("--real-records", type=int, default=64, help="realnoise_dev records for the sanity check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--output-root", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.output_root) if args.output_root else PROJECT_ROOT / "outputs" / "model_selection" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    reliability = not args.no_reliability_head
    py = sys.executable
    rows: list[dict] = []
    for cand in args.candidates:
        backbone, width = cand.split(":")
        width_i = int(width)
        run_id = f"sel_{args.model_variant}_{backbone}_w{width_i}_{args.mode}_s{args.seed}"
        run_dir = out / "runs" / run_id
        train_cmd = [py, "-u", str(TRAIN), "--model-variant", args.model_variant, "--mode", args.mode,
                     "--backbone", backbone, "--d-model", str(width_i), "--epochs", str(args.epochs),
                     "--batch-size", str(args.batch_size), "--steps-per-epoch", str(args.steps_per_epoch),
                     "--max-val-batches", str(args.max_val_batches), "--base-seed", str(args.seed),
                     "--device", args.device, "--num-workers", str(args.num_workers),
                     "--output-dir", str(out / "runs"), "--run-id", run_id]
        if reliability:
            train_cmd.append("--reliability-head")
        if args.amp:
            train_cmd.append("--amp")
        row: dict = {"candidate": cand, "backbone": backbone, "d_model": width_i, "run_id": run_id,
                     "n_parameters": parameter_count(backbone, width_i, args.model_variant, reliability)}
        try:
            _run(train_cmd, args.dry_run)
            if args.dry_run:
                rows.append(row)
                continue
            summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
            row["primary_val_rmse_mv"] = float(summary["best_val_rmse_mv"])
            row["best_epoch"] = int(summary["best_epoch"])
            ckpt = summary["checkpoint"]
            sec_json = run_dir / f"val_{args.secondary_mode}.json"
            _run([py, "-u", str(EVAL), "--checkpoint", ckpt, "--mode", args.secondary_mode, "--split", "val",
                  "--batch-size", str(args.batch_size), "--eval-steps", str(args.max_val_batches), "--no-advanced-metrics",
                  "--device", args.device, "--seed", str(args.seed), "--metrics-output", str(sec_json)], False)
            row["secondary_val_rmse_mv"] = float(json.loads(sec_json.read_text(encoding="utf-8"))["rmse_mv"])
            _run([py, "-u", str(INFER), "--checkpoint", ckpt, "--split", "realnoise_dev", "--max-records",
                  str(args.real_records), "--batch-size", str(args.batch_size), "--device", args.device,
                  "--output-dir", str(run_dir / "real_inference_dev")], False)
            real = json.loads((run_dir / "real_inference_dev" / "summary.json").read_text(encoding="utf-8"))
            row["real_input_finite"] = bool(real["all_finite"])
            row["realnoise_dev_recon_lead_consistency_mv"] = float(real["mean_recon_lead_consistency_mv"])
        except subprocess.CalledProcessError as exc:
            row["error"] = f"command failed with exit code {exc.returncode}"
        rows.append(row)
        (out / "selection_rows.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    if args.dry_run:
        print(json.dumps(rows, indent=2))
        return
    decision = select(rows)
    result = {"protocol": "RESEARCH_LOCK model selection step A (validation data only)", "args": vars(args),
              "candidates": rows, "decision": decision}
    (out / "selection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["| candidate | params | val RMSE mV (primary) | val RMSE mV (secondary) | real-input finite |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['candidate']} | {r['n_parameters']/1e6:.2f} M | {r.get('primary_val_rmse_mv', 'n/a')} | "
                     f"{r.get('secondary_val_rmse_mv', 'n/a')} | {r.get('real_input_finite', r.get('error', 'n/a'))} |")
    lines += ["", f"Chosen: **{decision['chosen']}** (best by RMSE: {decision['best_by_rmse']}). Rule: {decision['rule']}."]
    (out / "selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()

"""Run a trained checkpoint on REAL recordings (no clean reference, no Stage 2) — WORK_PLAN 2.2.

Default split: realnoise_test (PTB-XL fold-10 records with noise annotations, no pacemaker).
Per record it saves: Stage 4 lead corruption probabilities, amplitude summaries, and
Einthoven/Goldberger lead-consistency residuals (mV) of the observed input and of the
reconstruction. Optionally saves signals (observed + reconstructed, mV) as .npz.

Example:
  python -u scripts/pipeline/infer_real.py --checkpoint outputs/runs/<run>/best_model.pt --max-records 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead  # noqa: E402
from thesis_pipeline.corruption_electrode.lead_matrix import ELECTRODES  # noqa: E402
from thesis_pipeline.data.ptbxl_noise_annotations import LEAD_NAMES  # noqa: E402
from thesis_pipeline.data.splits import select_split_metadata  # noqa: E402
from thesis_pipeline.evaluation.lead_consistency import lead_consistency_residuals  # noqa: E402
from thesis_pipeline.experiment.baff_batching import record_path  # noqa: E402
from thesis_pipeline.training.device import apply_determinism, resolve_device  # noqa: E402
from thesis_pipeline.training.model_loading import build_trainer_from_checkpoint  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument(
        "--split",
        choices=["realnoise_test", "realnoise_dev", "electrode_problems_case_series"],
        default="realnoise_test",
        help="realnoise_dev for model selection / tuning; realnoise_test only for the final evaluation",
    )
    ap.add_argument("--max-records", type=int, default=0, help="0 = all records of the split")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=0, help="Seeds MC-dropout sampling in Stage 4")
    ap.add_argument("--no-filter", action="store_true", help="Skip the device filter (input already device-filtered)")
    ap.add_argument("--save-signals", action="store_true", help="Save observed/reconstructed mV signals per record")
    ap.add_argument("--output-dir", type=str, default=None, help="Default: <checkpoint folder>/real_inference/<split>")
    args = ap.parse_args()

    apply_determinism(seed=int(args.seed), deterministic_algorithms=True)
    _, paths = load_config()
    device = resolve_device(args.device)
    trainer, payload = build_trainer_from_checkpoint(
        Path(args.checkpoint), noise_pools_dir=paths.noise_pools_dir, device=device, fs_hz=float(args.fs)
    )
    graph = trainer.runtime_graph

    meta = select_split_metadata(load_ptbxl_metadata(paths.ptbxl_database_csv), paths.splits_dir, args.split)
    if args.max_records > 0:
        meta = meta.iloc[: int(args.max_records)]
    out_dir = Path(args.output_dir) if args.output_dir else Path(args.checkpoint).resolve().parent / "real_inference" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_signals:
        (out_dir / "signals").mkdir(exist_ok=True)

    rows: list[dict] = []
    ids = [int(i) for i in meta.index]
    for start in range(0, len(ids), int(args.batch_size)):
        chunk = ids[start : start + int(args.batch_size)]
        observed = np.stack(
            [read_clean_ecg_time_lead(record_path(meta.loc[i], paths.ptbxl_root, int(args.fs)), expected_fs=int(args.fs))[0] for i in chunk]
        )
        with torch.no_grad():
            state = graph.run_real_with_model(
                torch.from_numpy(observed), trainer.model, apply_filter=not bool(args.no_filter)
            )
        obs_mv = state.observed_ecg_tensor.cpu().numpy()
        rec_mv = state.reconstructed_mv.cpu().numpy()
        probs = state.stage4_uncertainty_outputs.corruption_probs.cpu().numpy()
        rel_lead = state.stage4_uncertainty_outputs.reliability_lead
        rel_electrode = state.stage4_uncertainty_outputs.reliability_electrode
        rel_lead = None if rel_lead is None else rel_lead.cpu().numpy()  # (B, T, 12)
        rel_electrode = None if rel_electrode is None else rel_electrode.cpu().numpy()  # (B, T, 10)
        for k, ecg_id in enumerate(chunk):
            row: dict = {"ecg_id": ecg_id, "finite": bool(np.isfinite(rec_mv[k]).all())}
            row["observed_rms_mv"] = float(np.sqrt(np.mean(obs_mv[k] ** 2)))
            row["recon_rms_mv"] = float(np.sqrt(np.mean(rec_mv[k] ** 2)))
            row["recon_minus_observed_rms_mv"] = float(np.sqrt(np.mean((rec_mv[k] - obs_mv[k]) ** 2)))
            for name, value in lead_consistency_residuals(obs_mv[k]).items():
                row[f"observed_{name}_mv"] = value
            for name, value in lead_consistency_residuals(rec_mv[k]).items():
                row[f"recon_{name}_mv"] = value
            for j, lead in enumerate(LEAD_NAMES):
                row[f"stage4_prob_{lead}"] = float(probs[k, j])
            if rel_lead is not None:
                for j, lead in enumerate(LEAD_NAMES):
                    row[f"rel_lead_{lead}"] = float(rel_lead[k, :, j].mean())
                    row[f"rel_lead_{lead}_max"] = float(rel_lead[k, :, j].max())
                for j, electrode in enumerate(ELECTRODES):
                    row[f"rel_electrode_{electrode}"] = float(rel_electrode[k, :, j].mean())
            rows.append(row)
            if args.save_signals:
                np.savez_compressed(out_dir / "signals" / f"{ecg_id}.npz", observed_mv=obs_mv[k], reconstructed_mv=rec_mv[k])
        print(f"processed {min(start + len(chunk), len(ids))}/{len(ids)}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "per_record.csv", index=False)
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "model_variant": payload.get("model_variant"),
        "train_arm": (payload.get("config_snapshot") or {}).get("train_arm"),
        "split": args.split,
        "n_records": int(len(table)),
        "all_finite": bool(table["finite"].all()),
        "device_filter_applied": not bool(args.no_filter),
        "mean_observed_lead_consistency_mv": float(table["observed_mean_rms_mv"].mean()),
        "mean_recon_lead_consistency_mv": float(table["recon_mean_rms_mv"].mean()),
        "mean_recon_minus_observed_rms_mv": float(table["recon_minus_observed_rms_mv"].mean()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

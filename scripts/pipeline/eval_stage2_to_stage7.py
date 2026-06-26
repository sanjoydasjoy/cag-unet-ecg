"""Evaluate a trained Stage2->Stage7 checkpoint under a chosen corruption arm (BAFF cross-eval)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch

from sota_baselines.factory import BASELINE_MODEL_TYPES, build_baseline
from thesis_pipeline.config import load_config
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, split_by_official_folds
from thesis_pipeline.experiment.baff_batching import sample_batches
from thesis_pipeline.pipeline.runtime_graph import (
    FailureAwarePhysioPipelineTorch,
    MultiTaskReconstructionHead,
)
from thesis_pipeline.training.checkpointing import load_checkpoint
from thesis_pipeline.training.device import apply_determinism, resolve_device
from thesis_pipeline.training.loops import (
    LoopConfig,
    evaluate_baseline_one_epoch,
    evaluate_one_epoch,
)
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer
from thesis_pipeline.evaluation.metric_registry import MetricRegistryConfig, evaluation_metadata
from thesis_pipeline.evaluation.morphology_diagnostics import print_morphology_diagnostics_summary
from thesis_pipeline.evaluation.peak_utils import DEFAULT_PEAK_MATCH_TOLERANCE_MS


def _read_checkpoint_meta(path: Path, *, map_location: str | torch.device) -> tuple[str | None, int | None]:
    payload = torch.load(path, map_location=map_location)
    return payload.get("model_variant"), payload.get("encoder_input_channels")


def _run_baseline_eval(*, args: Any, cfg: Any, paths: Any, eval_df: Any, device: Any, base_seed: int) -> None:
    """Evaluate a SOTA baseline on the same corruption arm + metric registry."""
    model_type = str(args.model_type)
    denoiser = build_baseline(
        model_type,
        device=str(device),
        fs_hz=float(args.fs),
        weights_path=args.baseline_weights,
        vendor_dir=args.baseline_vendor_dir,
        noise_type=int(args.baseline_noise_type),
        n_shots=int(args.baseline_n_shots),
        native_fs_hz=args.baseline_native_fs,
        deviation_note=args.baseline_deviation_note,
    )

    runtime_graph = FailureAwarePhysioPipelineTorch(
        fs_hz=float(args.fs),
        noise_pools_dir=paths.noise_pools_dir,
        device=device,
        model_variant="m2",  # only Stage-2/Stage-3 are used; variant is irrelevant here
    )

    eval_mode = str(args.mode)
    stage2_config = cfg.get("corruption", {}).get(eval_mode, None)
    batches, seed_records = sample_batches(
        eval_df,
        split_name=str(args.split),
        ptbxl_root=paths.ptbxl_root,
        fs=int(args.fs),
        batch_size=int(args.batch_size),
        steps=int(args.eval_steps),
        base_seed=base_seed,
        epoch=0,
        mode=eval_mode,
        stage2_config=stage2_config,
    )
    if not batches:
        raise SystemExit("No valid evaluation batches (check fs and PTB-XL paths).")

    loop_cfg = LoopConfig(
        grad_clip_norm=0.0,
        amp_enabled=False,
        amp_dtype=torch.float16,
        fs_hz=float(args.fs),
        lead_index=int(args.eval_lead_index),
        peak_match_tolerance_ms=float(args.peak_match_tolerance_ms),
        include_validation_advanced_metrics=True,
        collect_morphology_diagnostics=True,
        contract_checks=True,
    )
    metrics = evaluate_baseline_one_epoch(
        runtime_graph=runtime_graph,
        denoiser=denoiser,
        batches=batches,
        loop_cfg=loop_cfg,
        eval_mode=eval_mode,
    )

    train_arm = args.train_arm if args.train_arm is not None else "not_applicable"
    out: dict[str, Any] = {
        "protocol": "BAFF",
        "model_type": model_type,
        "model_family": denoiser.provenance.family,
        "baseline_provenance": denoiser.provenance.as_dict(),
        "train_arm": str(train_arm),
        "eval_arm": eval_mode,
        "domain_shift": "in_domain" if str(train_arm) == eval_mode else "cross_domain",
        "split": str(args.split),
        "checkpoint": None,
        "base_seed": base_seed,
        "eval_steps": int(args.eval_steps),
        "batch_size": int(args.batch_size),
        "n_batches": len(batches),
        "n_seed_records": len(seed_records),
        "model_variant": model_type,
    }
    out.update({k: float(v) for k, v in metrics.items() if isinstance(v, (float, int))})
    out.update(
        evaluation_metadata(
            MetricRegistryConfig(
                fs_hz=float(args.fs),
                lead_index=int(args.eval_lead_index),
                peak_match_tolerance_ms=float(args.peak_match_tolerance_ms),
            )
        )
    )
    out.update(
        {
            "test_loss_total": float(out.get("loss_total", float("nan"))),
            "test_corr": float(out.get("corr", float("nan"))),
            "test_pcc": float(out.get("pcc", float("nan"))),
            "test_rmse": float(out.get("rmse", float("nan"))),
            "test_prd": float(out.get("prd", float("nan"))),
            "test_mae": float(out.get("mae", float("nan"))),
            "test_snr": float(out.get("snr", float("nan"))),
            "test_snr_imp": float(out.get("snr_imp", float("nan"))),
        }
    )
    if "rmse" in out:
        out["mse"] = float(out["rmse"]) ** 2

    metrics_path = Path(args.metrics_output)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_path.with_suffix(".csv")
    flat = {k: v for k, v in out.items() if isinstance(v, (str, int, float, bool)) or v is None}
    with csv_path.open("w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=list(flat.keys()))
        writer.writeheader()
        writer.writerow(flat)

    out["metrics_csv"] = str(csv_path.resolve())
    metrics_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print_morphology_diagnostics_summary(out)
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="BAFF evaluation: load checkpoint, eval on split with eval corruption arm")
    ap.add_argument("--checkpoint", type=str, default=None, help="Required for m0/m1/m2; unused by SOTA baselines")
    ap.add_argument(
        "--model-type",
        choices=["m0", "m1", "m2", *BASELINE_MODEL_TYPES],
        default=None,
        help="m0/m1/m2 evaluate a trained checkpoint; descod/cbam_dae/bandpass evaluate a SOTA baseline.",
    )
    ap.add_argument("--baseline-weights", type=str, default=None, help="Override checkpoint for descod (defaults to shipped)")
    ap.add_argument("--baseline-vendor-dir", type=str, default=None, help="Vendored official repo dir for DL baselines")
    ap.add_argument("--baseline-noise-type", type=int, default=1, choices=[1, 2], help="DeScoD shipped checkpoint (BW split)")
    ap.add_argument("--baseline-n-shots", type=int, default=1, help="DeScoD diffusion ensemble averaging (1/3/5/10)")
    ap.add_argument(
        "--baseline-native-fs",
        type=float,
        default=None,
        help="DeScoD native rate for the segment adapter. Default 250 (shipped QTDB weights); "
        "use 500 for weights retrained on Stage-2 corruption.",
    )
    ap.add_argument(
        "--baseline-deviation-note",
        type=str,
        default=None,
        help="Provenance label for this run, e.g. 'pretrained QTDB weights (domain shift)' or "
        "'retrained on Stage-2 corruption'. Recorded in metrics JSON for traceability.",
    )
    ap.add_argument("--mode", choices=["baseline", "latent"], required=True, help="Eval corruption arm (domain)")
    ap.add_argument("--train-arm", choices=["baseline", "latent"], default=None, help="Train arm (metadata only)")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--eval-steps", type=int, default=10, help="Number of evaluation batches")
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--seed", type=int, default=None, help="Alias for --base-seed")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--model-variant", choices=["m0", "m1", "m2"], default=None)
    ap.add_argument("--ablate-u-zero", action="store_true", help="Eval-only: set Stage-4 uncertainty maps to zero.")
    ap.add_argument("--ablate-film-off", action="store_true", help="Eval-only: disable FiLM (gamma=1, beta=0).")
    ap.add_argument(
        "--ablate-stage6-scaling-off",
        action="store_true",
        help="Eval-only: disable Stage-6 corruption-probability scaling.",
    )
    ap.add_argument(
        "--ablate-all",
        action="store_true",
        help="Eval-only: disable u, FiLM, and Stage-6 scaling together.",
    )
    ap.add_argument("--metrics-output", type=str, required=True, help="JSON path for aggregated metrics")
    ap.add_argument("--eval-lead-index", type=int, default=1, help="0-based PTB-XL lead index for advanced eval metrics")
    ap.add_argument(
        "--peak-match-tolerance-ms",
        type=float,
        default=DEFAULT_PEAK_MATCH_TOLERANCE_MS,
        help="R-peak matching tolerance for morphology/fiducial evaluation (ms)",
    )
    args = ap.parse_args()

    ablate_u = bool(args.ablate_u_zero or args.ablate_all)
    ablate_film = bool(args.ablate_film_off or args.ablate_all)
    ablate_s6 = bool(args.ablate_stage6_scaling_off or args.ablate_all)

    base_seed = int(args.base_seed if args.seed is None else args.seed)
    apply_determinism(seed=base_seed, deterministic_algorithms=True)

    cfg, paths = load_config()
    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    splits = split_by_official_folds(df)
    eval_df = splits[str(args.split)]
    if eval_df.empty:
        raise SystemExit(f"Split '{args.split}' is empty")

    device = resolve_device(args.device)

    model_type = str(args.model_type) if args.model_type else None
    if model_type in BASELINE_MODEL_TYPES:
        _run_baseline_eval(args=args, cfg=cfg, paths=paths, eval_df=eval_df, device=device, base_seed=base_seed)
        return

    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required for m0/m1/m2 evaluation.")
    ckpt_meta_variant, ckpt_meta_in_ch = _read_checkpoint_meta(Path(args.checkpoint), map_location=device)
    requested_variant = args.model_variant if args.model_variant is not None else model_type
    model_variant = str(requested_variant) if requested_variant is not None else str(ckpt_meta_variant or "m2")
    expected_in_ch = 24 if model_variant == "m1" else 12
    if ckpt_meta_variant is not None and ckpt_meta_variant != model_variant:
        raise SystemExit(
            f"Checkpoint model_variant mismatch: checkpoint={ckpt_meta_variant} requested={model_variant}"
        )
    if ckpt_meta_in_ch is not None and int(ckpt_meta_in_ch) != int(expected_in_ch):
        raise SystemExit(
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
        ablate_uncertainty_maps_zero=ablate_u,
        ablate_film_identity=ablate_film,
        ablate_stage6_prob_scaling_off=ablate_s6,
    )
    payload = load_checkpoint(
        path=Path(args.checkpoint),
        model=trainer.model,
        encoder=trainer.runtime_graph.encoder,
        stage4_model=trainer.runtime_graph.stage4_model,
        optimizer=None,
        scheduler=None,
        map_location=device,
        expected_model_variant=model_variant,
        expected_encoder_input_channels=expected_in_ch,
        require_full_state=True,
    )
    train_arm = args.train_arm
    if train_arm is None:
        snap = payload.get("config_snapshot") or {}
        train_arm = snap.get("mode", "unknown")

    eval_mode = str(args.mode)
    stage2_config = cfg.get("corruption", {}).get(eval_mode, None)
    batches, seed_records = sample_batches(
        eval_df,
        split_name=str(args.split),
        ptbxl_root=paths.ptbxl_root,
        fs=int(args.fs),
        batch_size=int(args.batch_size),
        steps=int(args.eval_steps),
        base_seed=base_seed,
        epoch=0,
        mode=eval_mode,
        stage2_config=stage2_config,
    )
    if not batches:
        raise SystemExit("No valid evaluation batches (check fs and PTB-XL paths).")

    loop_cfg = LoopConfig(
        grad_clip_norm=0.0,
        amp_enabled=False,
        amp_dtype=torch.float16,
        fs_hz=float(args.fs),
        lead_index=int(args.eval_lead_index),
        peak_match_tolerance_ms=float(args.peak_match_tolerance_ms),
        include_validation_advanced_metrics=True,
        collect_morphology_diagnostics=True,
        contract_checks=True,
    )
    metrics = evaluate_one_epoch(trainer=trainer, batches=batches, loop_cfg=loop_cfg)

    out: dict[str, Any] = {
        "protocol": "BAFF",
        "train_arm": str(train_arm),
        "eval_arm": eval_mode,
        "domain_shift": "in_domain" if str(train_arm) == eval_mode else "cross_domain",
        "split": str(args.split),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "base_seed": base_seed,
        "eval_steps": int(args.eval_steps),
        "batch_size": int(args.batch_size),
        "n_batches": len(batches),
        "n_seed_records": len(seed_records),
        "loaded_epoch": int(payload.get("epoch", -1)),
        "contract_version": payload.get("contract_version"),
        "model_variant": model_variant,
        "encoder_input_channels": int(expected_in_ch),
        "ablation": {
            "u_zero": ablate_u,
            "film_off": ablate_film,
            "stage6_scaling_off": ablate_s6,
            "all_off": bool(args.ablate_all),
        },
    }
    out.update({k: float(v) for k, v in metrics.items() if isinstance(v, (float, int))})
    out.update(
        evaluation_metadata(
            MetricRegistryConfig(
                fs_hz=float(args.fs),
                lead_index=int(args.eval_lead_index),
                peak_match_tolerance_ms=float(args.peak_match_tolerance_ms),
            )
        )
    )
    if "rmse" in out:
        out["mse"] = float(out["rmse"]) ** 2

    metrics_path = Path(args.metrics_output)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=list(out.keys()))
        writer.writeheader()
        writer.writerow(out)

    out["metrics_csv"] = str(csv_path.resolve())
    metrics_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print_morphology_diagnostics_summary(out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

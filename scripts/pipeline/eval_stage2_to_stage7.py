"""Evaluate a trained checkpoint (or a SOTA baseline) on a frozen split under a chosen corruption arm.

Synthetic evaluation: the clean split is corrupted with the matching NSTDB time segment
(val -> val noise, test -> test noise), with a fixed corruption seed per record. Every record
of the split is evaluated in manifest order unless --eval-steps caps the number of batches.
Model runtime settings are restored from the checkpoint. For real recordings use infer_real.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from sota_baselines.factory import BASELINE_MODEL_TYPES, build_baseline  # noqa: E402
from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata  # noqa: E402
from thesis_pipeline.data.splits import select_split_metadata  # noqa: E402
from thesis_pipeline.evaluation.metric_registry import MetricRegistryConfig, evaluation_metadata  # noqa: E402
from thesis_pipeline.evaluation.morphology_diagnostics import print_morphology_diagnostics_summary  # noqa: E402
from thesis_pipeline.evaluation.peak_utils import DEFAULT_PEAK_MATCH_TOLERANCE_MS  # noqa: E402
from thesis_pipeline.experiment.baff_batching import count_ordered_batches, iter_ordered_batches  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.training.device import apply_determinism, resolve_device  # noqa: E402
from thesis_pipeline.training.loops import LoopConfig, evaluate_baseline_one_epoch, evaluate_one_epoch  # noqa: E402
from thesis_pipeline.training.model_loading import build_trainer_from_checkpoint  # noqa: E402


def _eval_batches(*, args: Any, cfg: Any, paths: Any, eval_df: Any, base_seed: int):
    eval_mode = str(args.mode)
    batches = iter_ordered_batches(
        eval_df,
        split_name=str(args.split),
        ptbxl_root=paths.ptbxl_root,
        fs=int(args.fs),
        batch_size=int(args.batch_size),
        base_seed=base_seed,
        mode=eval_mode,
        stage2_config=cfg["corruption"][eval_mode],
        max_batches=int(args.eval_steps),
    )
    n_batches = count_ordered_batches(len(eval_df), int(args.batch_size), int(args.eval_steps))
    n_records = min(len(eval_df), n_batches * int(args.batch_size))
    return batches, n_batches, n_records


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
        model_variant="m2",  # only Stage 2 / filter / Stage 3 are used; variant is irrelevant here
        settings=RuntimeSettings.from_config(cfg),
    )

    eval_mode = str(args.mode)
    batches, n_batches, n_records = _eval_batches(args=args, cfg=cfg, paths=paths, eval_df=eval_df, base_seed=base_seed)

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
        "n_batches": n_batches,
        "n_records": n_records,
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=str, default=None, help="Required for m0/m1/m2; unused by SOTA baselines")
    ap.add_argument(
        "--model-type",
        choices=["m0", "m1", "m2", *BASELINE_MODEL_TYPES],
        default=None,
        help="m0/m1/m2 evaluate a trained checkpoint (variant read from it); descod/cbam_dae/bandpass evaluate a baseline.",
    )
    ap.add_argument("--baseline-weights", type=str, default=None, help="Override checkpoint for descod (defaults to shipped)")
    ap.add_argument("--baseline-vendor-dir", type=str, default=None, help="Vendored official repo dir for DL baselines")
    ap.add_argument("--baseline-noise-type", type=int, default=1, choices=[1, 2], help="DeScoD shipped checkpoint (BW split)")
    ap.add_argument("--baseline-n-shots", type=int, default=1, help="DeScoD diffusion ensemble averaging (1/3/5/10)")
    ap.add_argument("--baseline-native-fs", type=float, default=None, help="DeScoD native rate for the segment adapter")
    ap.add_argument("--baseline-deviation-note", type=str, default=None, help="Provenance label recorded in metrics JSON")
    ap.add_argument("--mode", choices=["baseline", "latent", "dipole", "electrode"], required=True, help="Eval corruption arm (domain)")
    ap.add_argument("--train-arm", choices=["baseline", "latent", "dipole", "electrode"], default=None, help="Train arm (metadata only)")
    ap.add_argument("--split", choices=["val", "test"], default="test", help="Frozen manifest: clean_val or clean_test")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-steps", type=int, default=0, help="Max evaluation batches (0 = whole split)")
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--seed", type=int, default=None, help="Alias for --base-seed")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--model-variant", choices=["m0", "m1", "m2"], default=None, help="Optional check against the checkpoint")
    ap.add_argument("--ablate-u-zero", action="store_true", help="Eval-only: set Stage-4 uncertainty maps to zero.")
    ap.add_argument("--ablate-film-off", action="store_true", help="Eval-only: disable FiLM (gamma=1, beta=0).")
    ap.add_argument("--ablate-all", action="store_true", help="Eval-only: both ablations together.")
    ap.add_argument("--no-advanced-metrics", action="store_true", help="Skip morphology/fiducial/frequency metrics")
    ap.add_argument("--metrics-output", type=str, required=True, help="JSON path for aggregated metrics")
    ap.add_argument("--eval-lead-index", type=int, default=1, help="0-based PTB-XL lead index for advanced eval metrics")
    ap.add_argument(
        "--peak-match-tolerance-ms",
        type=float,
        default=DEFAULT_PEAK_MATCH_TOLERANCE_MS,
        help="R-peak matching tolerance for morphology/fiducial evaluation (ms)",
    )
    args = ap.parse_args()

    if not args.no_advanced_metrics:
        try:
            import neurokit2  # noqa: F401
        except ImportError:
            raise SystemExit(
                "neurokit2 is required for the interval/morphology metrics (without it PR/QRS/QT come out null). "
                "Install it (pip install neurokit2) or pass --no-advanced-metrics."
            )
    ablate_u = bool(args.ablate_u_zero or args.ablate_all)
    ablate_film = bool(args.ablate_film_off or args.ablate_all)

    base_seed = int(args.base_seed if args.seed is None else args.seed)
    apply_determinism(seed=base_seed, deterministic_algorithms=True)

    cfg, paths = load_config()
    eval_df = select_split_metadata(load_ptbxl_metadata(paths.ptbxl_database_csv), paths.splits_dir, str(args.split))
    device = resolve_device(args.device)

    model_type = str(args.model_type) if args.model_type else None
    if model_type in BASELINE_MODEL_TYPES:
        _run_baseline_eval(args=args, cfg=cfg, paths=paths, eval_df=eval_df, device=device, base_seed=base_seed)
        return

    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required for m0/m1/m2 evaluation.")
    trainer, payload = build_trainer_from_checkpoint(
        Path(args.checkpoint),
        noise_pools_dir=paths.noise_pools_dir,
        device=device,
        fs_hz=float(args.fs),
        ablate_uncertainty_maps_zero=ablate_u,
        ablate_film_identity=ablate_film,
    )
    model_variant = str(payload["model_variant"])
    requested = args.model_variant or model_type
    if requested is not None and requested != model_variant:
        raise SystemExit(f"Checkpoint model_variant={model_variant} but {requested} was requested")
    snap = payload.get("config_snapshot") or {}
    train_arm = args.train_arm or snap.get("train_arm", "unknown")

    eval_mode = str(args.mode)
    batches, n_batches, n_records = _eval_batches(args=args, cfg=cfg, paths=paths, eval_df=eval_df, base_seed=base_seed)
    loop_cfg = LoopConfig(
        grad_clip_norm=0.0,
        amp_enabled=False,
        amp_dtype=torch.float16,
        fs_hz=float(args.fs),
        lead_index=int(args.eval_lead_index),
        peak_match_tolerance_ms=float(args.peak_match_tolerance_ms),
        include_validation_advanced_metrics=not bool(args.no_advanced_metrics),
        collect_morphology_diagnostics=not bool(args.no_advanced_metrics),
        contract_checks=True,
    )
    metrics = evaluate_one_epoch(trainer=trainer, batches=batches, loop_cfg=loop_cfg, total_steps=n_batches)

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
        "n_batches": n_batches,
        "n_records": n_records,
        "loaded_epoch": int(payload.get("epoch", -1)),
        "contract_version": payload.get("contract_version"),
        "model_variant": model_variant,
        "encoder_input_channels": int(trainer.runtime_graph.encoder.encoder_input_channels),
        "ablation_u_zero": ablate_u,
        "ablation_film_off": ablate_film,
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

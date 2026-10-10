"""Export clean / corrupted / reconstructed ECGs (mV) for a frozen PTB-XL split.

Corruption is identical to eval_stage2_to_stage7.py for the same --seed (one fixed seed
per record, NSTDB noise segment matched to the split). Arrays are stored in mV after the
device filter, which is the space the downstream classifier and clinical metrics use.

Example:
  python -u scripts/pipeline/export_reconstructed_ecg.py --model-type m2 \
      --checkpoint outputs/runs/<run>/best_model.pt --mode baseline --split test --output-dir outputs/exports/<run>
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from sota_baselines.factory import BASELINE_MODEL_TYPES, build_baseline  # noqa: E402
from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata  # noqa: E402
from thesis_pipeline.data.ptbxl_labels import (  # noqa: E402
    aggregate_diagnostic_superclass,
    diagnostic_primary_label,
    load_scp_statements,
)
from thesis_pipeline.data.splits import resolve_split_name, select_split_metadata  # noqa: E402
from thesis_pipeline.experiment.baff_batching import count_ordered_batches, iter_ordered_batches  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.training.device import apply_determinism, resolve_device  # noqa: E402
from thesis_pipeline.training.model_loading import build_trainer_from_checkpoint  # noqa: E402
from thesis_pipeline.training.trainer import batch_seed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-type", choices=["m0", "m1", "m2", *BASELINE_MODEL_TYPES], required=True)
    ap.add_argument("--checkpoint", type=str, default=None, help="Required for m0/m1/m2")
    ap.add_argument("--baseline-weights", type=str, default=None, help="Optional baseline weights override")
    ap.add_argument("--baseline-vendor-dir", type=str, default=None)
    ap.add_argument("--baseline-noise-type", type=int, default=1, choices=[1, 2])
    ap.add_argument("--baseline-n-shots", type=int, default=1)
    ap.add_argument("--baseline-native-fs", type=float, default=None)
    ap.add_argument("--baseline-deviation-note", type=str, default=None)
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--mode", choices=["baseline", "latent", "dipole", "electrode"], required=True)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-batches", type=int, default=0, help="0 = whole split")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", type=str, required=True)
    args = ap.parse_args()

    apply_determinism(seed=int(args.seed), deterministic_algorithms=True)
    cfg, paths = load_config()
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_df = select_split_metadata(load_ptbxl_metadata(paths.ptbxl_database_csv), paths.splits_dir, args.split)
    agg_df = load_scp_statements(paths.ptbxl_scp_csv)
    model_type = str(args.model_type)
    eval_mode = str(args.mode)

    if model_type in BASELINE_MODEL_TYPES:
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
        graph = FailureAwarePhysioPipelineTorch(
            fs_hz=float(args.fs),
            noise_pools_dir=paths.noise_pools_dir,
            device=device,
            model_variant="m2",
            settings=RuntimeSettings.from_config(cfg),
        )
        trainer = None
    else:
        if args.checkpoint is None:
            raise SystemExit("--checkpoint is required for m0/m1/m2 export.")
        trainer, payload = build_trainer_from_checkpoint(
            Path(args.checkpoint), noise_pools_dir=paths.noise_pools_dir, device=device, fs_hz=float(args.fs)
        )
        if payload["model_variant"] != model_type:
            raise SystemExit(f"Checkpoint model_variant={payload['model_variant']} but --model-type {model_type}")
        graph = trainer.runtime_graph

    batches = iter_ordered_batches(
        split_df,
        split_name=args.split,
        ptbxl_root=paths.ptbxl_root,
        fs=int(args.fs),
        batch_size=int(args.batch_size),
        base_seed=int(args.seed),
        mode=eval_mode,
        stage2_config=cfg["corruption"][eval_mode],
        max_batches=int(args.max_batches),
    )
    n_batches = count_ordered_batches(len(split_df), int(args.batch_size), int(args.max_batches))

    record_ids: list[int] = []
    labels: list[str] = []
    label_sets: list[str] = []
    folds: list[int] = []
    clean_all: list[np.ndarray] = []
    corrupted_all: list[np.ndarray] = []
    recon_all: list[np.ndarray] = []

    for step, batch in enumerate(batches, start=1):
        clean = batch["clean_ecg"].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            if trainer is None:
                clean_mv, corrupted_mv, _clean_norm, stage3, offset, scale = graph._stage2_stage3(
                    clean=clean,
                    mode=eval_mode,
                    seed=batch_seed(batch),
                    stage2_config=batch["stage2_config"],
                    noise_split=batch["noise_split"],
                )
                recon_norm = denoiser(stage3)
            else:
                state = graph.run_with_model(
                    clean_ecg=clean,
                    stage6_model=trainer.model,
                    mode=eval_mode,
                    seed=batch_seed(batch),
                    stage2_config=batch["stage2_config"],
                    enforce_contracts=True,
                    noise_split=batch["noise_split"],
                )
                clean_mv = state.clean_ecg_tensor
                corrupted_mv = state.stage2_corrupted_tensor
                offset, scale = state.norm_median, state.norm_scale
                recon_norm = state.reconstruction_outputs["reconstructed_tensor"]
        recon_mv = recon_norm * scale + offset
        for k, ecg_id in enumerate(batch["ecg_ids"]):
            row = split_df.loc[int(ecg_id)]
            record_ids.append(int(ecg_id))
            labels.append(diagnostic_primary_label(row["scp_codes"], agg_df))
            label_sets.append(";".join(aggregate_diagnostic_superclass(row["scp_codes"], agg_df)))
            folds.append(int(row["strat_fold"]))
            clean_all.append(clean_mv[k].detach().cpu().numpy().astype(np.float32))
            corrupted_all.append(corrupted_mv[k].detach().cpu().numpy().astype(np.float32))
            recon_all.append(recon_mv[k].detach().cpu().numpy().astype(np.float32))
        print(f"batch {step}/{n_batches}", flush=True)

    split_name = resolve_split_name(args.split)
    stem = f"{model_type}_{args.split}_reconstructed_ecg"
    out_path = output_dir / f"{stem}.npz"
    np.savez_compressed(
        out_path,
        record_id=np.asarray(record_ids, dtype=np.int64),
        label=np.asarray(labels, dtype=object),
        label_set=np.asarray(label_sets, dtype=object),
        clean_ecg=np.stack(clean_all, axis=0),
        corrupted_ecg=np.stack(corrupted_all, axis=0),
        reconstructed_ecg=np.stack(recon_all, axis=0),
        fold=np.asarray(folds, dtype=np.int64),
        split=np.asarray(split_name),
        mode=np.asarray(eval_mode),
        model_type=np.asarray(model_type),
        space=np.asarray("mV_device_filtered"),
    )
    manifest = {
        "model_type": model_type,
        "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
        "split": split_name,
        "mode": eval_mode,
        "seed": int(args.seed),
        "space": "mV_device_filtered",
        "output": str(out_path.resolve()),
        "n_records": len(record_ids),
        "label_type": "diagnostic_primary_superclass",
    }
    (output_dir / f"{stem}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (output_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=["record_id", "label", "label_set", "fold", "split", "mode", "model_type"])
        writer.writeheader()
        for rid, lab, label_set, fold in zip(record_ids, labels, label_sets, folds):
            writer.writerow(
                {
                    "record_id": rid,
                    "label": lab,
                    "label_set": label_set,
                    "fold": fold,
                    "split": split_name,
                    "mode": eval_mode,
                    "model_type": model_type,
                }
            )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

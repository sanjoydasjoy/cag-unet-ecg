from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from sota_baselines.factory import BASELINE_MODEL_TYPES, build_baseline
from thesis_pipeline.config import load_config
from thesis_pipeline.data.ecg_dataset import PTBXLECGDataset
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, split_by_official_folds
from thesis_pipeline.data.ptbxl_labels import aggregate_diagnostic_superclass, diagnostic_primary_label, load_scp_statements
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch, MultiTaskReconstructionHead
from thesis_pipeline.preprocess.anchored_normalize import stage3_to_clinical
from thesis_pipeline.training.checkpointing import load_checkpoint
from thesis_pipeline.training.device import apply_determinism, resolve_device
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer


def _read_checkpoint_meta(path: Path, *, map_location: str | torch.device) -> tuple[str | None, int | None]:
    payload = torch.load(path, map_location=map_location)
    return payload.get("model_variant"), payload.get("encoder_input_channels")


def _collate_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    clean = torch.stack([sample["clean_ecg"] for sample in samples], dim=0)
    ecg_ids = [int(sample["ecg_id"]) for sample in samples]
    labels = [sample.get("label") for sample in samples]
    splits = [sample.get("split") for sample in samples]
    return {
        "clean_ecg": clean,
        "ecg_id": ecg_ids,
        "label": labels,
        "split": splits[0] if splits else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export reconstructed ECGs for a full PTB-XL split")
    ap.add_argument("--model-type", choices=["m0", "m1", "m2", *BASELINE_MODEL_TYPES], required=True)
    ap.add_argument("--checkpoint", type=str, default=None, help="Required for m0/m1/m2; optional for baselines")
    ap.add_argument("--baseline-weights", type=str, default=None, help="Optional baseline weights override")
    ap.add_argument("--baseline-vendor-dir", type=str, default=None)
    ap.add_argument("--baseline-noise-type", type=int, default=1, choices=[1, 2])
    ap.add_argument("--baseline-n-shots", type=int, default=1)
    ap.add_argument("--baseline-native-fs", type=float, default=None)
    ap.add_argument("--baseline-deviation-note", type=str, default=None)
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--mode", choices=["baseline", "latent"], required=True)
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--clinical-space", action="store_true", help="Store clean/corrupted/reconstructed in clinical units")
    args = ap.parse_args()

    apply_determinism(seed=int(args.seed), deterministic_algorithms=True)
    cfg, paths = load_config()
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    agg_df = load_scp_statements(paths.ptbxl_scp_csv)
    split_df = split_by_official_folds(df)[str(args.split)]
    if split_df.empty:
        raise SystemExit(f"Split '{args.split}' is empty")

    dataset = PTBXLECGDataset(split=str(args.split), paths=paths, cfg=cfg, fs_hz=int(args.fs), return_torch=True)
    loader = DataLoader(dataset, batch_size=int(args.batch_size), shuffle=False, collate_fn=_collate_samples)

    record_ids: list[int] = []
    labels: list[str] = []
    label_sets: list[str] = []
    folds: list[int] = []
    clean_all: list[np.ndarray] = []
    corrupted_all: list[np.ndarray] = []
    recon_all: list[np.ndarray] = []

    model_type = str(args.model_type)
    eval_mode = str(args.mode)
    stage2_config = cfg.get("corruption", {}).get(eval_mode, None)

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
        runtime_graph = FailureAwarePhysioPipelineTorch(
            fs_hz=float(args.fs),
            noise_pools_dir=paths.noise_pools_dir,
            device=device,
            model_variant="m2",
        )
        for batch in loader:
            clean = batch["clean_ecg"].to(device=device, dtype=torch.float32)
            ecg_ids = batch["ecg_id"]
            if isinstance(ecg_ids, torch.Tensor):
                ecg_ids = ecg_ids.tolist()
            for idx in range(int(clean.shape[0])):
                item_clean = clean[idx : idx + 1]
                clean_raw, stage2, clean_norm, stage3, norm_median, norm_scale = runtime_graph._stage2_stage3(
                    clean=item_clean,
                    mode=eval_mode,
                    seed=int(args.seed) + int(ecg_ids[idx]),
                    stage2_config=stage2_config,
                )
                recon = denoiser(stage3)
                if bool(args.clinical_space):
                    clean_out = stage3_to_clinical(clean_norm, norm_median, norm_scale)
                    corrupted_out = stage3_to_clinical(stage3, norm_median, norm_scale)
                    recon_out = stage3_to_clinical(recon, norm_median, norm_scale)
                else:
                    clean_out = clean_norm
                    corrupted_out = stage3
                    recon_out = recon
                record_ids.append(int(ecg_ids[idx]))
                row = split_df.loc[int(ecg_ids[idx])]
                diag_labels = aggregate_diagnostic_superclass(row["scp_codes"], agg_df)
                labels.append(diagnostic_primary_label(row["scp_codes"], agg_df))
                label_sets.append(";".join(diag_labels))
                folds.append(int(split_df.loc[int(ecg_ids[idx]), "strat_fold"]))
                clean_all.append(np.asarray(clean_out.detach().cpu(), dtype=np.float32))
                corrupted_all.append(np.asarray(corrupted_out.detach().cpu(), dtype=np.float32))
                recon_all.append(np.asarray(recon_out.detach().cpu(), dtype=np.float32))
    else:
        if args.checkpoint is None:
            raise SystemExit("--checkpoint is required for m0/m1/m2 export.")
        ckpt_meta_variant, ckpt_meta_in_ch = _read_checkpoint_meta(Path(args.checkpoint), map_location=device)
        requested_variant = model_type if model_type in {"m0", "m1", "m2"} else (ckpt_meta_variant or "m2")
        expected_in_ch = 24 if requested_variant == "m1" else 12
        if ckpt_meta_variant is not None and ckpt_meta_variant != requested_variant:
            raise SystemExit(
                f"Checkpoint model_variant mismatch: checkpoint={ckpt_meta_variant} requested={requested_variant}"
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
            model_variant=requested_variant,
        )
        load_checkpoint(
            path=Path(args.checkpoint),
            model=trainer.model,
            encoder=trainer.runtime_graph.encoder,
            stage4_model=trainer.runtime_graph.stage4_model,
            optimizer=None,
            scheduler=None,
            map_location=device,
            expected_model_variant=requested_variant,
            expected_encoder_input_channels=expected_in_ch,
            require_full_state=True,
        )
        trainer.model.eval()
        trainer.runtime_graph.encoder.eval()
        for batch in loader:
            clean = batch["clean_ecg"].to(device=device, dtype=torch.float32)
            ecg_ids = batch["ecg_id"]
            if isinstance(ecg_ids, torch.Tensor):
                ecg_ids = ecg_ids.tolist()
            for idx in range(int(clean.shape[0])):
                item_clean = clean[idx : idx + 1]
                batch_one = {
                    "clean_ecg": item_clean,
                    "seed": int(args.seed) + int(ecg_ids[idx]),
                    "mode": eval_mode,
                    "stage2_config": stage2_config,
                }
                with torch.no_grad():
                    out = trainer.forward_batch(batch_one, enforce_contracts=True)
                clean_norm = out["clean_tensor"]
                stage3 = out["corrupted_tensor"]
                recon = out["reconstructed_tensor"]
                if bool(args.clinical_space):
                    state = trainer.runtime_graph._stage2_stage3(
                        clean=item_clean,
                        mode=eval_mode,
                        seed=int(args.seed) + int(ecg_ids[idx]),
                        stage2_config=stage2_config,
                    )
                    clean_raw, stage2, clean_norm_ref, stage3_ref, norm_median, norm_scale = state
                    clean_out = stage3_to_clinical(clean_norm_ref, norm_median, norm_scale)
                    corrupted_out = stage3_to_clinical(stage3_ref, norm_median, norm_scale)
                    recon_out = stage3_to_clinical(recon, norm_median, norm_scale)
                else:
                    clean_out = clean_norm
                    corrupted_out = stage3
                    recon_out = recon
                record_ids.append(int(ecg_ids[idx]))
                row = split_df.loc[int(ecg_ids[idx])]
                diag_labels = aggregate_diagnostic_superclass(row["scp_codes"], agg_df)
                labels.append(diagnostic_primary_label(row["scp_codes"], agg_df))
                label_sets.append(";".join(diag_labels))
                folds.append(int(split_df.loc[int(ecg_ids[idx]), "strat_fold"]))
                clean_all.append(np.asarray(clean_out.detach().cpu(), dtype=np.float32))
                corrupted_all.append(np.asarray(corrupted_out.detach().cpu(), dtype=np.float32))
                recon_all.append(np.asarray(recon_out.detach().cpu(), dtype=np.float32))

    clean_arr = np.stack(clean_all, axis=0)
    corrupted_arr = np.stack(corrupted_all, axis=0)
    recon_arr = np.stack(recon_all, axis=0)
    labels_arr = np.asarray(labels, dtype=object)
    label_sets_arr = np.asarray(label_sets, dtype=object)
    record_ids_arr = np.asarray(record_ids, dtype=np.int64)
    folds_arr = np.asarray(folds, dtype=np.int64)

    out_path = output_dir / f"{model_type}_{args.split}_reconstructed_ecg.npz"
    np.savez_compressed(
        out_path,
        record_id=record_ids_arr,
        label=labels_arr,
        label_set=label_sets_arr,
        clean_ecg=clean_arr,
        corrupted_ecg=corrupted_arr,
        reconstructed_ecg=recon_arr,
        fold=folds_arr,
        split=np.asarray(args.split),
        mode=np.asarray(eval_mode),
        model_type=np.asarray(model_type),
        space=np.asarray("clinical" if bool(args.clinical_space) else "stage3_normalized"),
    )

    manifest = {
        "model_type": model_type,
        "split": str(args.split),
        "mode": eval_mode,
        "space": "clinical" if bool(args.clinical_space) else "stage3_normalized",
        "output": str(out_path.resolve()),
        "n_records": int(len(record_ids_arr)),
        "label_type": "diagnostic_primary_superclass",
    }
    (output_dir / f"{model_type}_{args.split}_reconstructed_ecg.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    with (output_dir / f"{model_type}_{args.split}_reconstructed_ecg.csv").open("w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=["record_id", "label", "label_set", "fold", "split", "mode", "model_type", "space"])
        writer.writeheader()
        for rid, lab, label_set, fold in zip(record_ids_arr.tolist(), labels_arr.tolist(), label_sets_arr.tolist(), folds_arr.tolist()):
            writer.writerow(
                {
                    "record_id": int(rid),
                    "label": lab,
                    "label_set": label_set,
                    "fold": int(fold),
                    "split": str(args.split),
                    "mode": eval_mode,
                    "model_type": model_type,
                    "space": "clinical" if bool(args.clinical_space) else "stage3_normalized",
                }
            )

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
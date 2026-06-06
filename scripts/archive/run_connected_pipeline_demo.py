from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime

import numpy as np

from thesis_pipeline.config import load_config
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead, split_by_official_folds
from thesis_pipeline.experiment.layout import ensure_stage2_layout
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipeline


def _stable_seed(split: str, ecg_id: int, base_seed: int) -> int:
    payload = f"{split}:{ecg_id}:{base_seed}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def _pick_record_for_split(df_split, split_name: str, seed: int) -> tuple[int, object]:
    rs = seed + (11 if split_name == "train" else 22 if split_name == "val" else 33)
    chosen = df_split.sample(n=1, random_state=rs)
    ecg_id, row = next(chosen.iterrows())
    return int(ecg_id), row


def main() -> None:
    ap = argparse.ArgumentParser(description="Run connected Stage2->Stage7 runtime graph demo")
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--mode", choices=["baseline", "latent"], default="baseline")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-debug-tensors", action="store_true")
    args = ap.parse_args()

    cfg, paths = load_config()
    layout = ensure_stage2_layout(paths.outputs_dir)

    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    split_frames = split_by_official_folds(df)
    split_df = split_frames[args.split]
    if split_df.empty:
        raise SystemExit(f"Empty split: {args.split}")

    ecg_id, row = _pick_record_for_split(split_df, args.split, args.seed)
    record_path = paths.ptbxl_root / (str(row["filename_lr"]) if args.fs == 100 else str(row["filename_hr"]))
    clean, _fields = read_clean_ecg_time_lead(record_path, expected_fs=int(args.fs))

    seed = _stable_seed(args.split, ecg_id, args.seed)
    runtime = FailureAwarePhysioPipeline(fs_hz=float(args.fs), noise_pools_dir=paths.noise_pools_dir)
    state = runtime.run(
        clean_ecg=clean,
        mode=args.mode,
        seed=seed,
        stage2_config=cfg.get("corruption", {}).get(args.mode, None),
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    losses = {}
    for k, v in state.stage7_loss_system.items():
        losses[k] = float(v.detach().cpu()) if hasattr(v, "detach") else float(v)

    manifest = {
        "timestamp": stamp,
        "split": args.split,
        "mode": args.mode,
        "ecg_id": ecg_id,
        "seed": seed,
        "fs": args.fs,
        "losses": losses,
        "tensor_shapes": {
            "stage2_corrupted_tensor": list(state.stage2_corrupted_tensor.shape),
            "stage3_preprocessed_tensor": list(state.stage3_preprocessed_tensor.shape),
            "uncertainty_maps": list(state.stage4_uncertainty_outputs.uncertainty_maps.shape),
            "latent_embeddings": list(state.stage5_latent_embeddings.shape),
            "reconstructed_tensor": list(state.reconstruction_outputs["reconstructed_tensor"].shape),
        },
    }
    manifest_path = layout.manifests / f"connected_pipeline_{args.split}_{args.mode}_{stamp}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    seed_path = layout.seed_registry / f"seed_{args.split}_{ecg_id}_{stamp}.txt"
    seed_path.write_text(str(seed), encoding="utf-8")

    def _to_numpy(x):
        if hasattr(x, "detach"):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    if args.save_debug_tensors:
        np.save(layout.debug_tensors / f"stage2_{args.split}_{args.mode}_{ecg_id}_{stamp}.npy", _to_numpy(state.stage2_corrupted_tensor))
        np.save(layout.debug_tensors / f"stage3_{args.split}_{args.mode}_{ecg_id}_{stamp}.npy", _to_numpy(state.stage3_preprocessed_tensor))
        np.save(
            layout.debug_tensors / f"uncertainty_maps_{args.split}_{args.mode}_{ecg_id}_{stamp}.npy",
            _to_numpy(state.stage4_uncertainty_outputs.uncertainty_maps),
        )
        np.save(
            layout.debug_tensors / f"reconstruction_{args.split}_{args.mode}_{ecg_id}_{stamp}.npy",
            _to_numpy(state.reconstruction_outputs["reconstructed_tensor"]),
        )

    print(f"manifest={manifest_path}")
    loss_total = state.stage7_loss_system["loss_total"]
    if hasattr(loss_total, "detach"):
        loss_total = float(loss_total.detach().cpu())
    else:
        loss_total = float(loss_total)
    print(f"loss_total={loss_total:.6f}")


if __name__ == "__main__":
    main()

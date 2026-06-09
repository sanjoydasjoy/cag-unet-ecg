"""Retrain DeScoD-ECG (official vendored DDPM) on this thesis's Stage-2 corruption.

This produces the FAIR comparison arm: the same diffusion model architecture as
the official DeScoD, but trained on the identical Stage-2 corruption + Stage-3
normalization used by the M-models (instead of the shipped QTDB/NSTDB-BW weights).

The model and its loss come from the vendored official code (no reimplementation).
Evaluate the resulting weights with:
  python scripts/pipeline/eval_stage2_to_stage7.py --model-type descod \
      --baseline-weights runs/descod_baseline.pt --baseline-native-fs 500 ...

Example:
  python scripts/pipeline/train_descod.py --mode baseline --epochs 100 \
      --steps 200 --batch-size 8 --device cuda --out runs/descod_baseline.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from sota_baselines.descod_ecg.model_wrapper import build_descod_ddpm
from sota_baselines.training_data import generate_segment_dataset
from thesis_pipeline.config import load_config
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, split_by_official_folds
from thesis_pipeline.experiment.baff_batching import sample_batches
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from thesis_pipeline.training.device import apply_determinism, resolve_device

_DEFAULT_VENDOR = Path(__file__).resolve().parents[2] / "src" / "sota_baselines" / "descod_ecg" / "_vendor"


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrain DeScoD DDPM on Stage-2 corruption")
    ap.add_argument("--mode", choices=["baseline", "latent"], required=True)
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8, help="PTB-XL records per sampling step")
    ap.add_argument("--steps", type=int, default=200, help="Sampling steps (data generation)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-batch-size", type=int, default=64, help="Segment minibatch size")
    ap.add_argument("--segment-length", type=int, default=512)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--vendor-dir", type=str, default=None)
    ap.add_argument("--init", choices=["scratch", "pretrained"], default="scratch")
    ap.add_argument("--pretrained-noise-type", type=int, default=1, choices=[1, 2])
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    apply_determinism(seed=int(args.base_seed), deterministic_algorithms=False)
    device = resolve_device(args.device)
    cfg, paths = load_config()
    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    splits = split_by_official_folds(df)
    train_df = splits[str(args.split)]
    if train_df.empty:
        raise SystemExit(f"Split '{args.split}' is empty")

    runtime_graph = FailureAwarePhysioPipelineTorch(
        fs_hz=float(args.fs), noise_pools_dir=paths.noise_pools_dir, device=device, model_variant="m2"
    )
    stage2_config = cfg.get("corruption", {}).get(str(args.mode), None)
    batches, _ = sample_batches(
        train_df,
        split_name=str(args.split),
        ptbxl_root=paths.ptbxl_root,
        fs=int(args.fs),
        batch_size=int(args.batch_size),
        steps=int(args.steps),
        base_seed=int(args.base_seed),
        epoch=0,
        mode=str(args.mode),
        stage2_config=stage2_config,
    )
    print(f"Generating training segments from {len(batches)} batches ...")
    noisy, clean = generate_segment_dataset(
        runtime_graph, batches, mode=str(args.mode), segment_length=int(args.segment_length)
    )
    print(f"Segments: noisy={tuple(noisy.shape)} clean={tuple(clean.shape)}")

    vendor_dir = Path(args.vendor_dir) if args.vendor_dir else _DEFAULT_VENDOR
    init_weights = None
    if args.init == "pretrained":
        init_weights = vendor_dir / "check_points" / f"noise_type_{int(args.pretrained_noise_type)}" / "model.pth"
    ddpm, _config = build_descod_ddpm(vendor_dir, device, weights_path=init_weights)
    ddpm.train()

    ds = TensorDataset(noisy, clean)
    loader = DataLoader(ds, batch_size=int(args.train_batch_size), shuffle=True, drop_last=True)
    optimizer = torch.optim.Adam(ddpm.parameters(), lr=float(args.lr))

    for epoch in range(int(args.epochs)):
        running = 0.0
        n = 0
        for noisy_b, clean_b in loader:
            noisy_b = noisy_b.to(device).unsqueeze(1)
            clean_b = clean_b.to(device).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            loss = ddpm(clean_b, noisy_b)  # official p_losses(clean, noisy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddpm.model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach().cpu())
            n += 1
        print(f"epoch {epoch + 1}/{args.epochs} | loss={running / max(1, n):.6f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ddpm.state_dict(), out_path)
    print(json.dumps({"saved": str(out_path.resolve()), "n_segments": int(noisy.shape[0])}, indent=2))


if __name__ == "__main__":
    main()

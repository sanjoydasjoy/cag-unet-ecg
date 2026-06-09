"""Standalone inference / smoke test for the real DeScoD-ECG wrapper.

Runs the official vendored model + shipped pretrained weights on a synthetic
(B, T, 12) tensor to verify it loads and is shape-preserving:

    python -m sota_baselines.descod_ecg.infer --device cpu --time 1024
"""

from __future__ import annotations

import argparse

import torch

from .model_wrapper import DeScoDDenoiser


def main() -> None:
    ap = argparse.ArgumentParser(description="DeScoD-ECG real wrapper smoke test")
    ap.add_argument("--weights", type=str, default=None, help="Override checkpoint (defaults to shipped)")
    ap.add_argument("--vendor-dir", type=str, default=None)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--noise-type", type=int, default=1, choices=[1, 2])
    ap.add_argument("--n-shots", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--time", type=int, default=1024)
    args = ap.parse_args()

    model = DeScoDDenoiser(
        weights_path=args.weights,
        device=args.device,
        vendor_dir=args.vendor_dir,
        noise_type=args.noise_type,
        n_shots=args.n_shots,
    )
    x = torch.randn(args.batch, args.time, 12)
    y = model(x)
    print(f"input={tuple(x.shape)} output={tuple(y.shape)} finite={bool(torch.isfinite(y).all())}")
    print(f"provenance={model.provenance.as_dict()}")


if __name__ == "__main__":
    main()

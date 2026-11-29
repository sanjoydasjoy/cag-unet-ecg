"""Parameter counts and CPU inference time of the released models (computational-cost table of the paper).

Time is for one 10 s 12-lead record (batch 1), the mean of five calls after one warm-up call, with four torch threads. Times
depend on the machine; the proposed variants include the five Monte Carlo passes of the corruption estimator.

  python scripts/evaluate/benchmark_inference.py --runs-root checkpoints/runs
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from cagunet.config import load_config  # noqa: E402
from cagunet.evaluation.denoisers import build_baseline_module, load_denoiser  # noqa: E402
from cagunet.training.model_loading import build_trainer_from_checkpoint  # noqa: E402

RUNS = ("m0_electrode_u1_w128_conv_s0", "m0_rel_electrode_u1_w128_conv_s0", "m1_rel_electrode_u1_w128_conv_s0",
        "m2_rel_electrode_u1_w128_conv_s0", "unet12_electrode_conv_s0", "cbam_dae_electrode_conv_s0")


def count_parameters(checkpoint: Path, noise_pools_dir: Path) -> int:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "model_variant" in payload:
        trainer, _ = build_trainer_from_checkpoint(checkpoint, noise_pools_dir=noise_pools_dir, device=torch.device("cpu"))
        modules = (trainer.model, trainer.runtime_graph.encoder, trainer.runtime_graph.stage4_model)
        return sum(p.numel() for m in modules for p in m.parameters())
    model_type = payload.get("model_type") or "unet12"
    module, _ = build_baseline_module(model_type, tuple(payload["widths"]) if "widths" in payload else None)
    return sum(p.numel() for p in module.parameters())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=Path, default=_ROOT / "checkpoints" / "runs")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--calls", type=int, default=5)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    _, paths = load_config()
    record = torch.randn(1, 5000, 12, generator=torch.Generator().manual_seed(0))
    print(f"{'run':36s} {'parameters':>11s} {'ms per record':>14s}")
    for run in RUNS:
        checkpoint = args.runs_root / run / "best_model.pt"
        model = load_denoiser(checkpoint, noise_pools_dir=paths.noise_pools_dir, device=torch.device("cpu"))
        with torch.no_grad():
            model.run(record, None)
            start = time.perf_counter()
            for _ in range(args.calls):
                model.run(record, None)
        milliseconds = 1000 * (time.perf_counter() - start) / args.calls
        print(f"{run:36s} {count_parameters(checkpoint, paths.noise_pools_dir):>11,d} {milliseconds:>14.1f}")


if __name__ == "__main__":
    main()

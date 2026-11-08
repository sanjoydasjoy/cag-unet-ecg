"""Speed check of the proposed model on the GPU: where does a training step spend its time?

Runs a few dozen real training steps (same data, noise arm, settings and fp16 as the training notebooks) and prints:
  1. per-step time split into data wait / forward / backward+optimizer, for R0 and R3, with the deterministic-algorithm
     setting used in training (ON) and without it (OFF)
  2. the top GPU operations of one R3 configuration (torch.profiler)
  3. the attention kernel alone (B=8, T=5000, d=128, 8 heads): math vs memory-efficient vs flash, forward+backward
Nothing is trained or saved except the report text. Takes about 10 minutes on a T4.

Example (Kaggle):
  python -u scripts/experiments/profile_speed.py --mode electrode --out /kaggle/working/speed/report.txt
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ecg_dataset import PTBXLECGDataset  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import build_reconstruction_head  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import stage2_config_for  # noqa: E402
from thesis_pipeline.training.data_loading import TRAIN_SPLIT, PreparedTrainDataset, make_train_loader, train_batches  # noqa: E402
from thesis_pipeline.training.device import apply_determinism  # noqa: E402
from thesis_pipeline.training.loops import _optimizer_step, LoopConfig  # noqa: E402
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer  # noqa: E402
from thesis_pipeline.training.autocast_utils import autocast_context  # noqa: E402

LINES: list[str] = []


def say(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def build(variant: str, rel: bool, mode: str, workers: int, cfg, paths, backbone: str = "v1"):
    settings = RuntimeSettings.from_config(cfg)
    settings = dataclasses.replace(settings, backbone=backbone, d_model=128, reliability_head=rel)
    stage2_config = stage2_config_for(cfg, mode)
    ds = PreparedTrainDataset(
        PTBXLECGDataset(split=TRAIN_SPLIT, paths=paths, cfg=cfg, fs_hz=500, return_torch=True),
        fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, settings=settings, mode=mode,
        stage2_config=stage2_config, base_seed=0,
    )
    trainer = Stage2ToStage7Trainer.build(
        model=build_reconstruction_head(settings, variant), optimizer=None, scheduler=None, fs_hz=500.0,
        noise_pools_dir=paths.noise_pools_dir, device="cuda", amp_enabled=True, lr=1e-3, weight_decay=1e-4,
        scheduler_step_size=1, scheduler_gamma=0.98, schedule="plateau", total_optimizer_steps=1000, warmup_steps=200,
        model_variant=variant, ablate_uncertainty_maps_zero=False, ablate_film_identity=False, settings=settings,
    )
    loader = make_train_loader(ds, batch_size=8, num_workers=workers, base_seed=0, epoch=0, pin_memory=True)
    batches = train_batches(loader, base_seed=0, epoch=0, mode=mode, stage2_config=stage2_config)
    return trainer, batches


def time_steps(trainer, batches, n_warm: int, n_steps: int, profile: bool = False) -> dict[str, float]:
    loop_cfg = LoopConfig(amp_enabled=True, amp_dtype=torch.float16, grad_clip_norm=1.0)
    trainer.model.train()
    trainer.runtime_graph.encoder.train()
    it = iter(batches)
    t_data = t_fwd = t_bwd = 0.0
    prof = None
    if profile:
        from torch.profiler import ProfilerActivity, profile as tprofile
        prof = tprofile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
    torch.cuda.reset_peak_memory_stats()
    for i in range(n_warm + n_steps):
        if prof is not None and i == n_warm:
            prof.__enter__()
        sync()
        t0 = time.perf_counter()
        batch = next(it)
        t1 = time.perf_counter()
        with autocast_context(trainer.device, enabled=True, dtype=torch.float16):
            out = trainer.forward_batch(batch, enforce_contracts=True)
            loss = out["loss_total"]
        sync()
        t2 = time.perf_counter()
        trainer.backward_step(loss)
        _optimizer_step(trainer, loop_cfg)
        trainer.optimizer.zero_grad(set_to_none=True)
        sync()
        t3 = time.perf_counter()
        if i >= n_warm:
            t_data += t1 - t0
            t_fwd += t2 - t1
            t_bwd += t3 - t2
    if prof is not None:
        prof.__exit__(None, None, None)
        say("Top GPU operations (R3, deterministic ON), CUDA time over the measured steps:")
        for key in ("device_time_total", "cuda_time_total"):  # name differs between torch versions
            try:
                say(prof.key_averages().table(sort_by=key, row_limit=18))
                break
            except Exception as exc:  # noqa: BLE001 - report and keep going
                say(f"  (profiler table by {key} failed: {exc})")
    n = float(n_steps)
    return {"data": t_data / n, "fwd": t_fwd / n, "bwd": t_bwd / n,
            "mem_gb": torch.cuda.max_memory_allocated() / 1e9}


def attention_check() -> None:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    say("Attention kernel alone: B=8, heads=8, T=5000, head dim 16, fp16, forward + backward")
    q, k, v = (torch.randn(8, 8, 5000, 16, device="cuda", dtype=torch.float16, requires_grad=True) for _ in range(3))
    for det in (True, False):
        torch.use_deterministic_algorithms(det, warn_only=True)
        for name, backend in (("math", SDPBackend.MATH), ("mem-efficient", SDPBackend.EFFICIENT_ATTENTION),
                              ("flash", SDPBackend.FLASH_ATTENTION)):
            try:
                with sdpa_kernel(backend):
                    for _ in range(2):
                        F.scaled_dot_product_attention(q, k, v).sum().backward()
                    sync()
                    t0 = time.perf_counter()
                    for _ in range(5):
                        F.scaled_dot_product_attention(q, k, v).sum().backward()
                    sync()
                say(f"  deterministic={'ON ' if det else 'OFF'} {name:14s} {(time.perf_counter() - t0) / 5 * 1000:8.1f} ms per layer")
            except RuntimeError as exc:
                say(f"  deterministic={'ON ' if det else 'OFF'} {name:14s} not available ({str(exc).splitlines()[0][:90]})")
    torch.use_deterministic_algorithms(True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="electrode")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "GPU required"
    cfg, paths = load_config()
    say(f"GPU {torch.cuda.get_device_name(0)} | torch {torch.__version__} | arm {args.mode} | batch 8 | fp16")
    say(f"Training uses {(13283 + 7) // 8} steps per epoch; seconds per epoch = 1661 x seconds per step\n")

    configs = [(b, rung, det) for b in ("u1", "v1") for rung in (("R0", "m0", False), ("R3", "m2", True)) for det in (True, False)]
    for backbone, (label, variant, rel), det in configs:
        apply_determinism(seed=0, deterministic_algorithms=det)
        trainer, batches = build(variant, rel, args.mode, args.workers, cfg, paths, backbone)
        n_par = sum(p.numel() for p in trainer.all_trainable_parameters())
        t = time_steps(trainer, batches, n_warm=5, n_steps=int(args.steps))
        step = t["data"] + t["fwd"] + t["bwd"]
        say(f"{backbone} {label} ({n_par / 1e3:.0f} K params) deterministic={'ON ' if det else 'OFF'} | step {step:.3f} s = data {t['data']:.3f} + forward "
            f"{t['fwd']:.3f} + backward/opt {t['bwd']:.3f} | ~{step * 1661 / 60:.1f} min/epoch | peak GPU {t['mem_gb']:.2f} GB")
        del trainer, batches
        torch.cuda.empty_cache()
    say()
    apply_determinism(seed=0, deterministic_algorithms=True)
    try:
        trainer, batches = build("m2", True, args.mode, args.workers, cfg, paths)
        time_steps(trainer, batches, n_warm=3, n_steps=8, profile=True)
        del trainer, batches
    except Exception as exc:  # noqa: BLE001 - the timing table above is the main result
        say(f"profiler step failed: {type(exc).__name__}: {exc}")
    torch.cuda.empty_cache()
    say()
    try:
        attention_check()
    except Exception as exc:  # noqa: BLE001
        say(f"attention check failed: {type(exc).__name__}: {exc}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()

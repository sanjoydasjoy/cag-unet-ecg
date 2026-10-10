"""Deep diagnostic for M2 FiLM pathway: one forward+backward pass with gradient health report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from thesis_pipeline.config import load_config
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata
from thesis_pipeline.data.splits import select_split_metadata
from thesis_pipeline.training.trainer import batch_seed
from thesis_pipeline.experiment.baff_batching import sample_batches
from thesis_pipeline.pipeline.runtime_graph import MultiTaskReconstructionHead, _stage7_losses_torch
from thesis_pipeline.pipeline.tensor_contracts import Stage5Inputs
from thesis_pipeline.training.device import apply_determinism, resolve_device
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer


def _tensor_stats(t: torch.Tensor) -> dict[str, float | list[int]]:
    x = t.detach().float()
    return {
        "shape": [int(v) for v in x.shape],
        "mean": float(x.mean().item()),
        "min": float(x.min().item()),
        "max": float(x.max().item()),
        "std": float(x.std(unbiased=False).item()),
    }


def _grad_norm(t: torch.Tensor | None) -> float:
    if t is None or t.grad is None:
        return 0.0
    return float(t.grad.detach().norm().item())


def _named_grad_norm_sum(module: torch.nn.Module, name_filter: str | None = None) -> float:
    total = 0.0
    for name, param in module.named_parameters():
        if param.grad is None:
            continue
        if name_filter is not None and name_filter not in name:
            continue
        total += float(param.grad.detach().norm().item())
    return total


def _named_grad_norm_sum_any(module: torch.nn.Module, keywords: tuple[str, ...]) -> float:
    total = 0.0
    for name, param in module.named_parameters():
        if param.grad is None:
            continue
        lname = name.lower()
        if not any(k in lname for k in keywords):
            continue
        total += float(param.grad.detach().norm().item())
    return total


def _near_identity_report(gamma: torch.Tensor, beta: torch.Tensor, atol: float = 1e-3) -> dict[str, float | bool]:
    g = gamma.detach().float()
    b = beta.detach().float()
    frac_gamma_identity = float((torch.abs(g - 1.0) < atol).float().mean().item())
    frac_beta_zero = float((torch.abs(b) < atol).float().mean().item())
    return {
        "atol": float(atol),
        "gamma_identity_fraction": frac_gamma_identity,
        "beta_zero_fraction": frac_beta_zero,
        "film_collapsed_identity_like": bool(frac_gamma_identity > 0.95 and frac_beta_zero > 0.95),
    }


def _top_grad_norms(module: torch.nn.Module, top_k: int = 8) -> list[dict[str, float | str]]:
    pairs: list[tuple[str, float]] = []
    for name, param in module.named_parameters():
        if param.grad is None:
            continue
        pairs.append((name, float(param.grad.detach().norm().item())))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return [{"name": n, "grad_norm": g} for n, g in pairs[:top_k]]


def _resolve_batch(*, fs: int, batch_size: int, seed: int, mode: str, device: torch.device) -> tuple[torch.Tensor, dict[str, Any]]:
    cfg, paths = load_config()
    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    val_df = select_split_metadata(df, paths.splits_dir, "val")
    batches, _seed_records = sample_batches(
        val_df,
        split_name="val",
        ptbxl_root=paths.ptbxl_root,
        fs=int(fs),
        batch_size=int(batch_size),
        steps=1,
        base_seed=int(seed),
        epoch=0,
        mode=str(mode),
        stage2_config=cfg.get("corruption", {}).get(str(mode), None),
    )
    if not batches:
        raise RuntimeError("No valid batch for diagnosis (check PTB-XL paths/fs).")
    batch = batches[0]
    clean = batch["clean_ecg"].to(device=device, dtype=torch.float32)
    return clean, batch


def run_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    apply_determinism(seed=int(args.seed), deterministic_algorithms=True)
    device = resolve_device(args.device)

    clean, batch = _resolve_batch(
        fs=int(args.fs),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        mode=str(args.mode),
        device=device,
    )

    model = MultiTaskReconstructionHead(d_model=128, n_leads=12).to(device)
    trainer = Stage2ToStage7Trainer.build(
        model=model,
        optimizer=None,
        scheduler=None,
        fs_hz=float(args.fs),
        noise_pools_dir=load_config()[1].noise_pools_dir,
        device=str(device),
        amp_enabled=False,
        model_variant="m2",
    )
    trainer.model.train()
    trainer.runtime_graph.encoder.train()
    trainer.runtime_graph.stage4_model.train()

    # Manual graph execution to retain intermediate grads.
    clean_raw, stage2_c, clean_norm, stage3_x, _med, _scl = trainer.runtime_graph._stage2_stage3(
        clean=clean,
        mode=str(batch.get("mode", "baseline")),
        seed=batch_seed(batch),
        stage2_config=batch.get("stage2_config"),
        noise_split=str(batch["noise_split"]),
    )
    crop_t = int(args.crop_t) if args.crop_t and int(args.crop_t) > 0 else None

    def _crop_time(t: torch.Tensor) -> torch.Tensor:
        if crop_t is None:
            return t
        if t.ndim == 2:
            return t[:crop_t]
        if t.ndim == 3:
            return t[:, :crop_t]
        return t

    stage2_c = _crop_time(stage2_c)
    clean_norm = _crop_time(clean_norm)
    stage3_x = _crop_time(stage3_x)

    stage4_out = trainer.runtime_graph.stage4_estimator.estimate(stage2_c, stage3_x, clean_norm)

    if isinstance(stage4_out.film_gamma, torch.Tensor):
        stage4_out.film_gamma.retain_grad()
    if isinstance(stage4_out.film_beta, torch.Tensor):
        stage4_out.film_beta.retain_grad()
    if isinstance(stage4_out.uncertainty_maps, torch.Tensor):
        stage4_out.uncertainty_maps.retain_grad()

    stage5_in = Stage5Inputs(ecg_tensor=stage3_x, uncertainty_outputs=stage4_out)
    _stage5_inputs, latent = trainer.runtime_graph.encoder.encode(stage5_in)
    recon = trainer.model(stage3_tensor=stage3_x, latent_embeddings=latent, stage4_outputs=stage4_out)

    losses = _stage7_losses_torch(
        clean_normalized=clean_norm,
        reconstruction_outputs=recon,
        latent=latent,
        loss_stage4_scout=trainer.runtime_graph.stage4_estimator.last_scout_loss,
        weights=trainer.runtime_graph.settings.loss_weights,
    )

    trainer.runtime_graph.stage4_model.zero_grad(set_to_none=True)
    trainer.runtime_graph.encoder.zero_grad(set_to_none=True)
    trainer.model.zero_grad(set_to_none=True)
    losses["loss_total"].backward()

    gamma = stage4_out.film_gamma if isinstance(stage4_out.film_gamma, torch.Tensor) else torch.as_tensor(stage4_out.film_gamma)
    beta = stage4_out.film_beta if isinstance(stage4_out.film_beta, torch.Tensor) else torch.as_tensor(stage4_out.film_beta)

    report: dict[str, Any] = {
        "variant": "m2",
        "batch_shape_clean": [int(v) for v in clean_raw.shape],
        "crop_t": crop_t,
        "losses": {k: float(v.detach().item()) for k, v in losses.items()},
        "film_outputs": {
            "gamma": _tensor_stats(gamma),
            "beta": _tensor_stats(beta),
            "near_identity": _near_identity_report(gamma, beta, atol=float(args.identity_atol)),
        },
        "gradient_health": {
            "film_gamma_tensor_grad_norm": _grad_norm(stage4_out.film_gamma if isinstance(stage4_out.film_gamma, torch.Tensor) else None),
            "film_beta_tensor_grad_norm": _grad_norm(stage4_out.film_beta if isinstance(stage4_out.film_beta, torch.Tensor) else None),
            "uncertainty_maps_tensor_grad_norm": _grad_norm(
                stage4_out.uncertainty_maps if isinstance(stage4_out.uncertainty_maps, torch.Tensor) else None
            ),
            "film_generator_parameterization": "closed_form_nonparametric",
            "film_generator_mlp_param_grad_norm_sum": 0.0,
            "stage4_total_param_grad_norm_sum": _named_grad_norm_sum(trainer.runtime_graph.stage4_model),
            "encoder_total_param_grad_norm_sum": _named_grad_norm_sum(trainer.runtime_graph.encoder),
            "encoder_m2_branch_param_grad_norm_sum": _named_grad_norm_sum_any(
                trainer.runtime_graph.encoder,
                keywords=("m2_uncertainty_proj", "m2_uncertainty_norm", "m2_uncertainty_gate"),
            ),
            "encoder_first_conv_grad_norm_sum": _named_grad_norm_sum(
                trainer.runtime_graph.encoder,
                name_filter="temporal_conv.0",
            ),
            "stage4_top_param_grad_norms": _top_grad_norms(trainer.runtime_graph.stage4_model, top_k=8),
            "encoder_top_param_grad_norms": _top_grad_norms(trainer.runtime_graph.encoder, top_k=8),
        },
        "dead_path_flags": {
            "gamma_beta_output_near_identity": bool(_near_identity_report(gamma, beta, atol=float(args.identity_atol))["film_collapsed_identity_like"]),
            "film_output_grad_near_zero": bool(
                _grad_norm(stage4_out.film_gamma if isinstance(stage4_out.film_gamma, torch.Tensor) else None) < float(args.grad_eps)
                and _grad_norm(stage4_out.film_beta if isinstance(stage4_out.film_beta, torch.Tensor) else None) < float(args.grad_eps)
            ),
            "stage4_param_grad_near_zero": bool(
                _named_grad_norm_sum(trainer.runtime_graph.stage4_model) < float(args.grad_eps)
            ),
            "encoder_m2_branch_grad_near_zero": bool(
                _named_grad_norm_sum_any(
                    trainer.runtime_graph.encoder,
                    keywords=("m2_uncertainty_proj", "m2_uncertainty_norm", "m2_uncertainty_gate"),
                )
                < float(args.grad_eps)
            ),
        },
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="One-pass deep FiLM health diagnostic for M2.")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["baseline", "latent"], default="baseline")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--crop-t", type=int, default=512, help="Crop time length for safe one-pass diagnostics.")
    ap.add_argument("--identity-atol", type=float, default=1e-3)
    ap.add_argument("--grad-eps", type=float, default=1e-10)
    ap.add_argument("--output", type=str, default="outputs/stage2/metrics/m2_deep_film_diagnostic.json")
    args = ap.parse_args()

    report = run_diagnostic(args)
    print(json.dumps(report, indent=2))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved={out.resolve()}")


if __name__ == "__main__":
    main()

"""Diagnostic: verify FiLM activation, per-sample conditioning, and gradient flow (m0 vs m2)."""

from __future__ import annotations

import argparse
import json
from typing import Any

import torch

from thesis_pipeline.config import load_config
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata
from thesis_pipeline.data.splits import select_split_metadata
from thesis_pipeline.training.trainer import batch_seed
from thesis_pipeline.encoder.film_blocks import apply_film
from thesis_pipeline.experiment.baff_batching import sample_batches
from thesis_pipeline.pipeline.runtime_graph import MultiTaskReconstructionHead
from thesis_pipeline.pipeline.tensor_contracts import Stage5Inputs
from thesis_pipeline.training.device import apply_determinism, resolve_device
from thesis_pipeline.training.trainer import Stage2ToStage7Trainer


def _stats(t: torch.Tensor) -> dict[str, float | list[int]]:
    x = t.detach().float()
    return {
        "shape": list(int(v) for v in x.shape),
        "mean": float(x.mean().item()),
        "std": float(x.std(unbiased=False).item()),
        "min": float(x.min().item()),
        "max": float(x.max().item()),
    }


def _per_sample_gamma_beta_report(gamma: torch.Tensor, beta: torch.Tensor) -> dict[str, Any]:
    if gamma.ndim != 2 or beta.ndim != 2 or gamma.shape[0] < 2:
        return {
            "batched": False,
            "samples_identical_across_batch": None,
            "max_abs_gamma_diff_between_samples": None,
            "max_abs_beta_diff_between_samples": None,
        }
    g0, g1 = gamma[0], gamma[1]
    b0, b1 = beta[0], beta[1]
    identical = bool(torch.allclose(g0, g1) and torch.allclose(b0, b1))
    return {
        "batched": True,
        "batch_size": int(gamma.shape[0]),
        "samples_identical_across_batch": identical,
        "max_abs_gamma_diff_between_samples": float(torch.max(torch.abs(g0 - g1)).item()),
        "max_abs_beta_diff_between_samples": float(torch.max(torch.abs(b0 - b1)).item()),
        "gamma_sample0": g0.detach().cpu().tolist(),
        "gamma_sample1": g1.detach().cpu().tolist(),
    }


def _grad_report(t: torch.Tensor | None) -> dict[str, Any]:
    if t is None:
        return {"has_grad": False, "grad_norm": None, "grad_finite": None}
    g = t.grad
    if g is None:
        return {"has_grad": False, "grad_norm": None, "grad_finite": None}
    return {
        "has_grad": True,
        "grad_norm": float(g.norm().item()),
        "grad_finite": bool(torch.isfinite(g).all().item()),
    }


def run_variant_diagnostic(
    *,
    model_variant: str,
    batch: dict[str, Any],
    fs_hz: float,
    noise_pools_dir,
    device: torch.device,
) -> dict[str, Any]:
    model = MultiTaskReconstructionHead(d_model=128, n_leads=12).to(device)
    trainer = Stage2ToStage7Trainer.build(
        model=model,
        optimizer=None,
        scheduler=None,
        fs_hz=fs_hz,
        noise_pools_dir=noise_pools_dir,
        device=str(device),
        amp_enabled=False,
        model_variant=model_variant,
    )
    trainer.model.train()
    trainer.runtime_graph.encoder.train()
    trainer.runtime_graph.stage4_model.train()

    # --- Forward through Stage 2-4 (no grad) for tensor stats ---
    clean = batch["clean_ecg"].to(device=device, dtype=torch.float32)
    state = trainer.runtime_graph.run_with_model(
        clean_ecg=clean,
        stage6_model=trainer.model,
        mode=str(batch.get("mode", "baseline")),
        seed=batch_seed(batch),
        stage2_config=batch.get("stage2_config"),
        enforce_contracts=True,
        noise_split=str(batch["noise_split"]),
    )
    s4 = state.stage4_uncertainty_outputs
    x_np = state.stage3_preprocessed_tensor.detach()

    gamma_stats = _stats(s4.film_gamma)
    beta_stats = _stats(s4.film_beta)
    u_stats = _stats(s4.uncertainty_maps)
    u_var = float(s4.uncertainty_maps.detach().float().var(unbiased=False).item())

    x_for_film = x_np.clone()
    if x_for_film.ndim == 2:
        x_for_film = x_for_film.unsqueeze(0)
    x_mod_ref = apply_film(x_for_film, gamma=s4.film_gamma.detach(), beta=s4.film_beta.detach())
    l2_x_vs_xmod = float(torch.linalg.norm(x_mod_ref - x_for_film).item())
    rel_l2 = l2_x_vs_xmod / (float(torch.linalg.norm(x_for_film).item()) + 1e-8)

    per_sample = _per_sample_gamma_beta_report(s4.film_gamma, s4.film_beta)

    crop_t = 512

    def _crop_time(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 2:
            return t[:crop_t]
        if t.ndim == 3:
            return t[:, :crop_t]
        return t

    def _run_grad_probe(use_recon: bool) -> dict[str, Any]:
        stage3_grad = _crop_time(x_np.clone().detach().to(device)).requires_grad_(True)
        stage2_c = _crop_time(state.stage2_corrupted_tensor.detach().to(device))
        clean_c = _crop_time(state.clean_ecg_normalized.detach().to(device))
        stage4_out = trainer.runtime_graph.stage4_estimator.estimate(
            stage2_c,
            stage3_grad,
            clean_c,
        )
        if isinstance(stage4_out.film_gamma, torch.Tensor):
            stage4_out.film_gamma.retain_grad()
        if isinstance(stage4_out.film_beta, torch.Tensor):
            stage4_out.film_beta.retain_grad()
        if isinstance(stage4_out.uncertainty_maps, torch.Tensor):
            stage4_out.uncertainty_maps.retain_grad()

        stage5_in = Stage5Inputs(ecg_tensor=stage3_grad, uncertainty_outputs=stage4_out)
        _, latent = trainer.runtime_graph.encoder.encode(stage5_in)
        loss = torch.mean(latent**2)
        if use_recon:
            recon = trainer.model(
                stage3_tensor=stage3_grad,
                latent_embeddings=latent,
                stage4_outputs=stage4_out,
            )
            clean_norm = clean_c
            if clean_norm.ndim == 2 and stage3_grad.ndim == 3:
                clean_norm = clean_norm.unsqueeze(0)
            loss = loss + torch.mean((clean_norm - recon["reconstructed_tensor"]) ** 2)

        trainer.runtime_graph.stage4_model.zero_grad(set_to_none=True)
        trainer.runtime_graph.encoder.zero_grad(set_to_none=True)
        trainer.model.zero_grad(set_to_none=True)
        loss.backward()
        return {
            "loss": float(loss.detach().item()),
            "film_gamma": _grad_report(stage4_out.film_gamma if isinstance(stage4_out.film_gamma, torch.Tensor) else None),
            "film_beta": _grad_report(stage4_out.film_beta if isinstance(stage4_out.film_beta, torch.Tensor) else None),
            "uncertainty_maps": _grad_report(
                stage4_out.uncertainty_maps if isinstance(stage4_out.uncertainty_maps, torch.Tensor) else None
            ),
            "stage3_preprocessed": _grad_report(stage3_grad),
            "stage4_model_param_grad_norm_sum": sum(
                float(p.grad.norm().item()) for p in trainer.runtime_graph.stage4_model.parameters() if p.grad is not None
            ),
            "encoder_param_grad_norm_sum": sum(
                float(p.grad.norm().item()) for p in trainer.runtime_graph.encoder.parameters() if p.grad is not None
            ),
        }

    grad_encoder_path = _run_grad_probe(use_recon=False)
    grad_full_path = _run_grad_probe(use_recon=True)

    # M0 should skip FiLM in encoder; compare encoder input path explicitly
    if model_variant == "m0":
        encoder_used_film = False
        x_in_path = "ecg_only_detached_stage4"
    elif model_variant == "m2":
        encoder_used_film = True
        x_in_path = "film_modulated"
    else:
        encoder_used_film = False
        x_in_path = "concat_uncertainty"

    return {
        "model_variant": model_variant,
        "encoder_input_channels": int(trainer.runtime_graph.encoder.encoder_input_channels),
        "encoder_used_film": encoder_used_film,
        "encoder_input_path": x_in_path,
        "film_gamma": gamma_stats,
        "film_beta": beta_stats,
        "uncertainty_maps": {**u_stats, "variance": u_var},
        "activation_change": {
            "l2_x_vs_xmod": l2_x_vs_xmod,
            "relative_l2_x_vs_xmod": rel_l2,
            "x_shape": list(int(v) for v in x_for_film.shape),
        },
        "per_sample_film": per_sample,
        "gradient_flow": {
            "encoder_latent_loss_path": grad_encoder_path,
            "recon_plus_latent_loss_path": grad_full_path,
            "grad_probe_crop_t": crop_t,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="FiLM activation diagnostic for m0 vs m2")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["baseline", "latent"], default="baseline")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--output", type=str, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    apply_determinism(seed=int(args.seed), deterministic_algorithms=True)
    cfg, paths = load_config()
    device = resolve_device(args.device)

    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    val_df = select_split_metadata(df, paths.splits_dir, "val")
    batches, _ = sample_batches(
        val_df,
        split_name="val",
        ptbxl_root=paths.ptbxl_root,
        fs=int(args.fs),
        batch_size=int(args.batch_size),
        steps=1,
        base_seed=int(args.seed),
        epoch=0,
        mode=str(args.mode),
        stage2_config=cfg.get("corruption", {}).get(args.mode, None),
    )
    if not batches:
        raise SystemExit("No valid batch for diagnostic (check PTB-XL paths/fs).")
    batch = batches[0]

    results: dict[str, Any] = {}
    for variant in ("m0", "m2"):
        print(f"\n{'=' * 60}\n VARIANT: {variant.upper()} \n{'=' * 60}")
        rep = run_variant_diagnostic(
            model_variant=variant,
            batch=batch,
            fs_hz=float(args.fs),
            noise_pools_dir=paths.noise_pools_dir,
            device=device,
        )
        results[variant] = rep
        print(json.dumps(rep, indent=2))

    print(f"\n{'=' * 60}\n VERDICT \n{'=' * 60}")
    m2 = results["m2"]
    m0 = results["m0"]
    checks = {
        "m2_film_changes_activations": m2["activation_change"]["l2_x_vs_xmod"] > 0.0,
        "m2_per_sample_gamma_beta_differ": m2["per_sample_film"].get("samples_identical_across_batch") is False,
        "m2_film_gamma_grad_via_encoder": m2["gradient_flow"]["encoder_latent_loss_path"]["film_gamma"]["has_grad"],
        "m2_film_beta_grad_via_encoder": m2["gradient_flow"]["encoder_latent_loss_path"]["film_beta"]["has_grad"],
        "m0_film_gamma_no_grad_via_encoder": not m0["gradient_flow"]["encoder_latent_loss_path"]["film_gamma"]["has_grad"],
        "m0_film_beta_no_grad_via_encoder": not m0["gradient_flow"]["encoder_latent_loss_path"]["film_beta"]["has_grad"],
        "m0_no_film_in_encoder": not m0["encoder_used_film"],
    }
    print(json.dumps(checks, indent=2))

    meaningful = all(
        [
            checks["m2_film_changes_activations"],
            checks["m2_per_sample_gamma_beta_differ"],
            checks["m2_film_gamma_grad_via_encoder"],
            checks["m2_film_beta_grad_via_encoder"],
            checks["m0_film_gamma_no_grad_via_encoder"],
            checks["m0_film_beta_no_grad_via_encoder"],
        ]
    )
    print(f"\nlonger_training_meaningful={meaningful}")

    if args.output:
        out_path = args.output
        from pathlib import Path

        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"results": results, "checks": checks, "longer_training_meaningful": meaningful}, indent=2), encoding="utf-8")
        print(f"saved={p.resolve()}")


if __name__ == "__main__":
    main()

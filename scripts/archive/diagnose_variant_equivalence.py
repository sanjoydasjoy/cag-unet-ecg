"""Behavioral equivalence audit: M0 vs M1 vs M2 on a fixed batch (shared Stage 3/4)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from thesis_pipeline.config import load_config
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, split_by_official_folds
from thesis_pipeline.encoder.adaptive_conditioning import FailureAwareEncoderTorch
from thesis_pipeline.encoder.film_blocks import apply_film
from thesis_pipeline.encoder.latent_modulation import modulate_latent_embeddings
from thesis_pipeline.experiment.baff_batching import sample_batches
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs, Stage5Inputs
from thesis_pipeline.training.device import apply_determinism, resolve_device


@dataclass
class ActivationBundle:
    post_input: torch.Tensor
    post_first_conv: torch.Tensor
    post_transformer: torch.Tensor
    latent: torch.Tensor


def _l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.norm(a.detach().float() - b.detach().float()).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(torch.linalg.norm(a.detach().float()).item()) + 1e-8
    return _l2(a, b) / denom


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.detach().float().reshape(-1)
    y = b.detach().float().reshape(-1)
    if x.numel() == 0 or y.numel() == 0:
        return float("nan")
    return float(F.cosine_similarity(x.unsqueeze(0), y.unsqueeze(0)).item())


def _stats(t: torch.Tensor) -> dict[str, float | list[int]]:
    x = t.detach().float()
    return {
        "shape": list(int(v) for v in x.shape),
        "mean": float(x.mean().item()),
        "std": float(x.std(unbiased=False).item()),
        "min": float(x.min().item()),
        "max": float(x.max().item()),
    }


def _sync_m2_from_m0(m0: FailureAwareEncoderTorch, m2: FailureAwareEncoderTorch) -> None:
    m2.load_state_dict(m0.state_dict())


def _sync_m1_ecg_backbone_from_m0(m0: FailureAwareEncoderTorch, m1: FailureAwareEncoderTorch) -> None:
    """Align M1 with M0 on shared layers; ECG slice of first conv from M0, uncertainty slice zeroed."""
    m1.temporal_conv[1].load_state_dict(m0.temporal_conv[1].state_dict())
    m1.transformer.load_state_dict(m0.transformer.state_dict())
    m1.norm.load_state_dict(m0.norm.state_dict())
    w0 = m0.temporal_conv[0].weight.data
    w1 = m1.temporal_conv[0].weight.data
    w1.zero_()
    w1[:, : m0.n_leads, :].copy_(w0)
    if m0.temporal_conv[0].bias is not None and m1.temporal_conv[0].bias is not None:
        m1.temporal_conv[0].bias.data.copy_(m0.temporal_conv[0].bias.data)


def _encode_with_hooks(encoder: FailureAwareEncoderTorch, stage5_in: Stage5Inputs) -> ActivationBundle:
    x = stage5_in.ecg_tensor
    u = stage5_in.uncertainty_outputs.uncertainty_maps
    gamma = stage5_in.uncertainty_outputs.film_gamma
    beta = stage5_in.uncertainty_outputs.film_beta

    if encoder.model_variant == "m2":
        x_in = modulate_latent_embeddings(x, film_parameters={"gamma": gamma, "beta": beta})
    elif encoder.model_variant == "m1":
        x_in = torch.cat([x, u.detach()], dim=-1)
    else:
        x_in = x

    if x_in.ndim == 2:
        x_batch = x_in.unsqueeze(0)
    elif x_in.ndim == 3:
        x_batch = x_in
    else:
        raise ValueError(f"Unexpected rank: {tuple(x_in.shape)}")

    conv_in = x_batch.transpose(1, 2)
    first_conv = encoder.temporal_conv[0](conv_in)
    post_first = first_conv.transpose(1, 2)
    feats = encoder.temporal_conv(conv_in).transpose(1, 2)
    latent = encoder.norm(encoder.transformer(feats))
    if x_in.ndim == 2:
        post_first = post_first.squeeze(0)
        latent = latent.squeeze(0)

    return ActivationBundle(
        post_input=x_in,
        post_first_conv=post_first,
        post_transformer=latent,
        latent=latent,
    )


def _gamma_beta_variation_report(gamma: torch.Tensor, beta: torch.Tensor, u: torch.Tensor) -> dict[str, Any]:
    g = gamma.detach().float()
    b = beta.detach().float()
    out: dict[str, Any] = {
        "film_gamma": _stats(g),
        "film_beta": _stats(b),
        "gamma_constant_across_time": True,
        "gamma_constant_across_samples": None,
        "beta_constant_across_samples": None,
    }
    if g.ndim == 2 and g.shape[0] >= 2:
        out["gamma_constant_across_samples"] = bool(torch.allclose(g[0], g[1]))
        out["beta_constant_across_samples"] = bool(torch.allclose(b[0], b[1]))
        out["max_abs_gamma_diff_between_samples"] = float(torch.max(torch.abs(g[0] - g[1])).item())
    if u.ndim == 3:
        u_t_std = float(u.std(dim=1).mean().item())
        out["uncertainty_temporal_variation_mean_std_over_time"] = u_t_std
    return out


def _m1_uncertainty_ablation(encoder: FailureAwareEncoderTorch, stage5_in: Stage5Inputs) -> dict[str, Any]:
    x = stage5_in.ecg_tensor
    u = stage5_in.uncertainty_outputs.uncertainty_maps
    if not isinstance(x, torch.Tensor) or not isinstance(u, torch.Tensor):
        raise TypeError("M1 ablation requires torch tensors")

    full_in = Stage5Inputs(ecg_tensor=x, uncertainty_outputs=stage5_in.uncertainty_outputs)
    zero_u = torch.zeros_like(u)
    zero_in = Stage5Inputs(
        ecg_tensor=x,
        uncertainty_outputs=Stage4Outputs(
            uncertainty_maps=zero_u,
            epistemic_scores=stage5_in.uncertainty_outputs.epistemic_scores,
            aleatoric_scores=stage5_in.uncertainty_outputs.aleatoric_scores,
            corruption_probs=stage5_in.uncertainty_outputs.corruption_probs,
            film_gamma=stage5_in.uncertainty_outputs.film_gamma,
            film_beta=stage5_in.uncertainty_outputs.film_beta,
        ),
    )
    full = _encode_with_hooks(encoder, full_in).latent
    z_u = _encode_with_hooks(encoder, zero_in).latent
    return {
        "latent_l2_full_vs_zero_uncertainty": _l2(full, z_u),
        "latent_rel_l2_full_vs_zero_uncertainty": _rel_l2(full, z_u),
        "uncertainty_ignored_if_rel_l2_near_zero": _rel_l2(full, z_u) < 1e-3,
    }


def _m1_channel_grad_probe(encoder: FailureAwareEncoderTorch, stage5_in: Stage5Inputs, device: torch.device) -> dict[str, Any]:
    encoder.zero_grad(set_to_none=True)
    x = stage5_in.ecg_tensor.detach().to(device).requires_grad_(False)
    u = stage5_in.uncertainty_outputs.uncertainty_maps.detach().to(device)
    s5 = Stage5Inputs(ecg_tensor=x, uncertainty_outputs=stage5_in.uncertainty_outputs)
    _, latent = encoder.encode(s5)
    loss = torch.mean(latent**2)
    loss.backward()

    conv0 = encoder.temporal_conv[0]
    grad_w = conv0.weight.grad
    if grad_w is None:
        return {"error": "no_grad_on_first_conv"}
    n_ecg = encoder.n_leads
    g_ecg = grad_w[:, :n_ecg, :]
    g_u = grad_w[:, n_ecg:, :]
    return {
        "loss": float(loss.detach().item()),
        "grad_norm_ecg_channels": float(g_ecg.norm().item()),
        "grad_norm_uncertainty_channels": float(g_u.norm().item()),
        "uncertainty_channels_used": float(g_u.norm().item()) > 1e-8,
        "ecg_channels_used": float(g_ecg.norm().item()) > 1e-8,
        "ratio_u_over_ecg_grad_norm": float(g_u.norm().item()) / (float(g_ecg.norm().item()) + 1e-8),
    }


def _collapse_verdict(
    *,
    latent_pairwise: dict[str, float],
    latent_pairwise_tied: dict[str, float],
    cos_tied: dict[str, dict[str, float]],
    m1_ablation: dict[str, Any],
    m1_grad: dict[str, Any],
    near_zero_thresh: float = 1e-3,
    rel_near_zero_thresh: float = 0.01,
) -> dict[str, Any]:
    tied = latent_pairwise_tied
    m0_m2_collapsed = tied["m0_vs_m2_rel"] < rel_near_zero_thresh
    m0_m1_collapsed = tied["m0_vs_m1_rel"] < rel_near_zero_thresh
    m1_m2_collapsed = tied["m1_vs_m2_rel"] < rel_near_zero_thresh
    m1_ignores_u = bool(m1_ablation.get("uncertainty_ignored_if_rel_l2_near_zero", False))

    pi = cos_tied["post_input"]
    pfc = cos_tied["post_first_conv"]
    first_layer_divergence = {
        "post_input_m0_vs_m2_cos": pi["m0_vs_m2"],
        "post_input_m0_vs_m1_ecg_slice_cos": pi["m0_vs_m1_ecg_slice"],
        "post_first_conv_m0_vs_m2_cos": pfc["m0_vs_m2"],
        "post_first_conv_m0_vs_m1_ecg_slice_cos": pfc.get("m0_vs_m1_ecg_slice", pfc.get("m0_vs_m1")),
        "post_transformer_m0_vs_m2_cos": cos_tied["post_transformer"]["m0_vs_m2"],
    }

    collapse_layer = None
    if m0_m2_collapsed:
        if abs(pi["m0_vs_m2"] - 1.0) < 1e-4:
            collapse_layer = "post_input (FiLM ineffective or identity)"
        elif abs(pfc["m0_vs_m2"] - 1.0) < 1e-4 and abs(pi["m0_vs_m2"] - 1.0) >= 1e-4:
            collapse_layer = "post_first_conv (divergence lost after conv)"
        else:
            collapse_layer = "post_transformer or earlier FiLM near-identity"

    return {
        "thresholds": {"abs_near_zero": near_zero_thresh, "rel_near_zero": rel_near_zero_thresh},
        "random_init_latent_pairwise": latent_pairwise,
        "weight_tied_latent_pairwise": tied,
        "flags": {
            "m1_behaves_like_m0": m0_m1_collapsed or m1_ignores_u,
            "m2_behaves_like_m0": m0_m2_collapsed,
            "m1_behaves_like_m2": m1_m2_collapsed,
            "m1_uncertainty_ignored_forward": m1_ignores_u,
            "m1_uncertainty_channels_zero_grad": not bool(m1_grad.get("uncertainty_channels_used", True)),
        },
        "collapse_layer_hint_m0_vs_m2": collapse_layer,
        "cosine_at_tied_weights": first_layer_divergence,
        "interpretation": _interpret_collapse(
            m0_m1_collapsed, m0_m2_collapsed, m1_m2_collapsed, m1_ignores_u, m1_grad
        ),
    }


def _interpret_collapse(m0_m1: bool, m0_m2: bool, m1_m2: bool, m1_u_ignored: bool, m1_grad: dict[str, Any]) -> str:
    parts: list[str] = []
    if m0_m2:
        parts.append("M2 collapses to M0 (FiLM path ineffective under tied weights).")
    else:
        parts.append("M2 differs from M0 at latent level (FiLM path active).")
    if m0_m1 or m1_u_ignored:
        parts.append("M1 collapses toward M0 or ignores uncertainty in forward ablation.")
    else:
        parts.append("M1 forward path uses uncertainty (non-trivial concat effect).")
    if m1_m2:
        parts.append("M1 and M2 latents are unexpectedly similar (formulation collapse).")
    if not m1_grad.get("uncertainty_channels_used", False):
        parts.append("M1 first-conv uncertainty channel gradients are zero after one step.")
    elif m1_grad.get("uncertainty_channels_used"):
        parts.append("M1 first-conv uncertainty channels receive non-zero gradients.")
    return " ".join(parts)


def run_audit(
    *,
    batch: dict[str, Any],
    fs_hz: float,
    noise_pools_dir: Path,
    device: torch.device,
    crop_t: int | None,
) -> dict[str, Any]:
    graph = FailureAwarePhysioPipelineTorch(
        fs_hz=fs_hz,
        noise_pools_dir=noise_pools_dir,
        device=device,
        model_variant="m2",
    )
    graph.stage4_model.eval()
    graph.encoder.eval()

    clean = batch["clean_ecg"].to(device=device, dtype=torch.float32)
    with torch.no_grad():
        (
            _clean_raw,
            stage2_c,
            clean_c,
            x,
            _norm_median,
            _norm_scale,
        ) = graph._stage2_stage3(
            clean=clean,
            mode=str(batch.get("mode", "baseline")),
            seed=int(batch.get("seed", 0)),
            stage2_config=batch.get("stage2_config"),
        )
        stage4_out = graph.stage4_estimator.estimate(stage2_c, x, clean_c)

    x = x.detach()
    stage2_c = stage2_c.detach()
    clean_c = clean_c.detach()

    def _crop_time(t: torch.Tensor) -> torch.Tensor:
        if crop_t is None:
            return t
        if t.ndim == 2:
            return t[:crop_t]
        if t.ndim == 3:
            return t[:, :crop_t]
        return t

    if crop_t is not None:
        x = _crop_time(x)
        stage2_c = _crop_time(stage2_c)
        clean_c = _crop_time(clean_c)
        u_maps = stage4_out.uncertainty_maps
        if isinstance(u_maps, torch.Tensor):
            u_cropped = _crop_time(u_maps)
            stage4_out = Stage4Outputs(
                uncertainty_maps=u_cropped,
                epistemic_scores=stage4_out.epistemic_scores,
                aleatoric_scores=stage4_out.aleatoric_scores,
                corruption_probs=stage4_out.corruption_probs,
                film_gamma=stage4_out.film_gamma,
                film_beta=stage4_out.film_beta,
            )

    stage5_in = Stage5Inputs(ecg_tensor=x, uncertainty_outputs=stage4_out)

    encoders = {
        "m0": FailureAwareEncoderTorch(model_variant="m0").to(device),
        "m1": FailureAwareEncoderTorch(model_variant="m1").to(device),
        "m2": FailureAwareEncoderTorch(model_variant="m2").to(device),
    }
    for enc in encoders.values():
        enc.eval()

    # --- Random-init forward (separate inits) ---
    acts_rand: dict[str, ActivationBundle] = {}
    for k, enc in encoders.items():
        acts_rand[k] = _encode_with_hooks(enc, stage5_in)

    lat_rand = {k: v.latent for k, v in acts_rand.items()}
    pairwise_rand = {
        "m0_vs_m1": _l2(lat_rand["m0"], lat_rand["m1"]),
        "m0_vs_m2": _l2(lat_rand["m0"], lat_rand["m2"]),
        "m1_vs_m2": _l2(lat_rand["m1"], lat_rand["m2"]),
        "m0_vs_m1_rel": _rel_l2(lat_rand["m0"], lat_rand["m1"]),
        "m0_vs_m2_rel": _rel_l2(lat_rand["m0"], lat_rand["m2"]),
        "m1_vs_m2_rel": _rel_l2(lat_rand["m1"], lat_rand["m2"]),
    }

    # --- Weight-tied fair comparison (M2←M0, M1 ECG backbone←M0) ---
    apply_determinism(seed=0, deterministic_algorithms=True)
    enc_m0 = FailureAwareEncoderTorch(model_variant="m0").to(device)
    apply_determinism(seed=0, deterministic_algorithms=True)
    enc_m2 = FailureAwareEncoderTorch(model_variant="m2").to(device)
    apply_determinism(seed=0, deterministic_algorithms=True)
    enc_m1 = FailureAwareEncoderTorch(model_variant="m1").to(device)
    _sync_m2_from_m0(enc_m0, enc_m2)
    _sync_m1_ecg_backbone_from_m0(enc_m0, enc_m1)
    for enc in (enc_m0, enc_m1, enc_m2):
        enc.eval()

    acts_tied = {
        "m0": _encode_with_hooks(enc_m0, stage5_in),
        "m1": _encode_with_hooks(enc_m1, stage5_in),
        "m2": _encode_with_hooks(enc_m2, stage5_in),
    }
    lat_tied = {k: v.latent for k, v in acts_tied.items()}
    pairwise_tied = {
        "m0_vs_m1": _l2(lat_tied["m0"], lat_tied["m1"]),
        "m0_vs_m2": _l2(lat_tied["m0"], lat_tied["m2"]),
        "m1_vs_m2": _l2(lat_tied["m1"], lat_tied["m2"]),
        "m0_vs_m1_rel": _rel_l2(lat_tied["m0"], lat_tied["m1"]),
        "m0_vs_m2_rel": _rel_l2(lat_tied["m0"], lat_tied["m2"]),
        "m1_vs_m2_rel": _rel_l2(lat_tied["m1"], lat_tied["m2"]),
    }

    def _align_for_cos(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Match shapes for cosine: compare ECG slice when channel counts differ."""
        if a.shape == b.shape:
            return a, b
        if a.ndim >= 2 and b.ndim >= 2 and a.shape[-1] != b.shape[-1]:
            c = min(int(a.shape[-1]), int(b.shape[-1]))
            return a[..., :c], b[..., :c]
        return a, b

    def _cos_block(key: str) -> dict[str, float]:
        a0, a1, a2 = acts_tied["m0"].__dict__[key], acts_tied["m1"].__dict__[key], acts_tied["m2"].__dict__[key]
        a0_m1, a1_m1 = _align_for_cos(a0, a1)
        a1_m2, a2_m2 = _align_for_cos(a1, a2)
        return {
            "m0_vs_m1_ecg_slice": _cosine(a0_m1, a1_m1),
            "m0_vs_m2": _cosine(a0, a2),
            "m1_vs_m2_ecg_slice": _cosine(a1_m2, a2_m2),
            "note_m1_vs_m0_at_post_input": "m0_vs_m1 uses first 12 channels only when M1 has 24-ch concat",
        }

    cos_tied = {
        "post_input": _cos_block("post_input"),
        "post_first_conv": _cos_block("post_first_conv"),
        "post_transformer": _cos_block("post_transformer"),
    }

    # Reference FiLM-modulated input (same for all variants' "after FiLM" point for M2)
    gamma = stage4_out.film_gamma
    beta = stage4_out.film_beta
    u = stage4_out.uncertainty_maps
    x_film = apply_film(x, gamma=gamma.detach(), beta=beta.detach())

    m1_ablation_tied = _m1_uncertainty_ablation(enc_m1, stage5_in)

    apply_determinism(seed=99, deterministic_algorithms=True)
    enc_m1_natural = FailureAwareEncoderTorch(model_variant="m1").to(device)
    enc_m1_natural.eval()
    m1_ablation_natural = _m1_uncertainty_ablation(enc_m1_natural, stage5_in)
    enc_m1_natural.train()
    m1_grad_natural = _m1_channel_grad_probe(enc_m1_natural, stage5_in, device)
    enc_m1_natural.eval()

    enc_m1.train()
    m1_grad_tied = _m1_channel_grad_probe(enc_m1, stage5_in, device)
    enc_m1.eval()

    gb_report = _gamma_beta_variation_report(
        stage4_out.film_gamma if isinstance(stage4_out.film_gamma, torch.Tensor) else torch.tensor(stage4_out.film_gamma),
        stage4_out.film_beta if isinstance(stage4_out.film_beta, torch.Tensor) else torch.tensor(stage4_out.film_beta),
        u if isinstance(u, torch.Tensor) else torch.tensor(u),
    )

    # M2: gamma/beta not constant across time (by construction lead-wise only)
    g = stage4_out.film_gamma
    b = stage4_out.film_beta
    m2_film_non_identity = bool(
        isinstance(g, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and (
            not torch.allclose(g, torch.ones_like(g), atol=1e-3)
            or not torch.allclose(b, torch.zeros_like(b), atol=1e-3)
        )
    )

    collapse = _collapse_verdict(
        latent_pairwise=pairwise_rand,
        latent_pairwise_tied=pairwise_tied,
        cos_tied=cos_tied,
        m1_ablation=m1_ablation_natural,
        m1_grad=m1_grad_natural,
    )

    return {
        "batch": {
            "mode": batch.get("mode"),
            "seed": batch.get("seed"),
            "ecg_shape": list(int(v) for v in x.shape),
            "crop_t": crop_t,
        },
        "section_1_forward_latent_pairwise": {
            "note": "Random init: large L2 expected. Weight-tied: isolates conditioning path only.",
            "random_init": pairwise_rand,
            "weight_tied_m2_and_m1_ecg_backbone_from_m0": pairwise_tied,
            "latent_shapes": {k: list(v.shape) for k, v in lat_tied.items()},
            "effectively_identical_if_rel_l2_lt_0.01": {
                "m0_vs_m1": pairwise_tied["m0_vs_m1_rel"] < 0.01,
                "m0_vs_m2": pairwise_tied["m0_vs_m2_rel"] < 0.01,
                "m1_vs_m2": pairwise_tied["m1_vs_m2_rel"] < 0.01,
            },
        },
        "section_2_activation_cosine_similarity_weight_tied": cos_tied,
        "section_2_post_input_l2_weight_tied": {
            "m0_vs_m1_ecg_slice": _l2(*_align_for_cos(acts_tied["m0"].post_input, acts_tied["m1"].post_input)),
            "m0_vs_m2": _l2(acts_tied["m0"].post_input, acts_tied["m2"].post_input),
            "m0_raw_vs_m2_film_reference": _l2(acts_tied["m0"].post_input, x_film),
            "m1_full_vs_m0_ecg_only": _l2(acts_tied["m1"].post_input[..., : enc_m0.n_leads], acts_tied["m0"].post_input),
        },
        "section_3_uncertainty_usage": {
            "m1_concat_ablation_weight_tied_zero_u_conv_weights": m1_ablation_tied,
            "m1_concat_ablation_natural_init": m1_ablation_natural,
            "m1_grad_first_conv_natural_init": m1_grad_natural,
            "m1_grad_first_conv_weight_tied": m1_grad_tied,
            "m2_film_gamma_beta": gb_report,
            "m2_film_non_identity_parameters": m2_film_non_identity,
        },
        "section_4_m1_channel_gradients": {
            "natural_init": m1_grad_natural,
            "weight_tied_zero_u_weights": m1_grad_tied,
        },
        "section_5_collapse_sanity": collapse,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="M0/M1/M2 behavioral equivalence audit")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["baseline", "latent"], default="baseline")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--crop-t", type=int, default=512, help="Crop time for grad-safe probes; None=full length")
    ap.add_argument("--output", type=str, default="outputs/stage2/metrics/variant_equivalence_audit.json")
    args = ap.parse_args()

    apply_determinism(seed=int(args.seed), deterministic_algorithms=True)
    cfg, paths = load_config()
    device = resolve_device(args.device)

    df = load_ptbxl_metadata(paths.ptbxl_database_csv)
    val_df = split_by_official_folds(df)["val"]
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
        raise SystemExit("No valid batch for audit.")

    crop = int(args.crop_t) if args.crop_t and args.crop_t > 0 else None
    report = run_audit(
        batch=batches[0],
        fs_hz=float(args.fs),
        noise_pools_dir=paths.noise_pools_dir,
        device=device,
        crop_t=crop,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nsaved={out.resolve()}")


if __name__ == "__main__":
    main()

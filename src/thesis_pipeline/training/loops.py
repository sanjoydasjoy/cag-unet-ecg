from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Iterable

import torch

from thesis_pipeline.evaluation.metric_registry import (
    EVALUATION_DERIVED_RATE_KEYS,
    EVALUATION_SUM_METRIC_KEYS,
    MetricRegistryConfig,
    compute_training_metrics,
    compute_validation_metrics,
)
from thesis_pipeline.evaluation.peak_utils import DEFAULT_PEAK_MATCH_TOLERANCE_MS

from .autocast_utils import autocast_context
from .progress_log import log_live
from .trainer import batch_seed


@dataclass(frozen=True)
class LoopConfig:
    grad_clip_norm: float
    amp_enabled: bool
    amp_dtype: torch.dtype
    fs_hz: float = 500.0
    lead_index: int = 1
    peak_match_tolerance_ms: float = DEFAULT_PEAK_MATCH_TOLERANCE_MS
    include_validation_advanced_metrics: bool = True
    collect_morphology_diagnostics: bool = False
    verbose_steps: bool = False
    log_every_n_steps: int = 25
    contract_checks: bool = True
    skip_non_finite_batches: bool = True
    grad_accum_steps: int = 1
    # Stop with a clear message instead of silently skipping hundreds of batches (diverged run).
    max_consecutive_skips: int = 25
    # AMP: never let the loss scale collapse below this (each skipped step halves it and it rarely recovers).
    amp_min_scale: float = 128.0


def _rmse_mv_terms(outputs: dict[str, Any]) -> tuple[float, int]:
    """Sum of squared error (mV^2) and sample count between reconstruction and clean reference in mV."""
    recon_mv = outputs["reconstructed_tensor"] * outputs["norm_scale"] + outputs["norm_median"]
    err = (recon_mv - outputs["clean_raw_tensor"]).double()
    return float(torch.sum(err * err).detach().cpu()), int(err.numel())


def parameters_finite(trainer: Any) -> tuple[bool, str]:
    """(all finite, name of the first non-finite parameter or the largest absolute value)."""
    worst = 0.0
    named = [
        *trainer.model.named_parameters(),
        *trainer.runtime_graph.encoder.named_parameters(),
        *trainer.runtime_graph.stage4_model.named_parameters(),
    ]
    for name, p in named:
        if not bool(torch.isfinite(p).all().item()):
            return False, f"non-finite parameter: {name}"
        worst = max(worst, float(p.detach().abs().max().item()))
    return True, f"max |parameter| = {worst:.3g}"


def _optimizer_step(trainer: Any, loop_cfg: LoopConfig) -> bool:
    """Unscale (AMP), clip, step. Returns False when the step was skipped for non-finite gradients."""
    params = trainer.all_trainable_parameters()
    if trainer.amp_enabled:
        trainer.scaler.unscale_(trainer.optimizer)
    if loop_cfg.grad_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(params, max_norm=loop_cfg.grad_clip_norm)
    grads = [p.grad for p in params if p.grad is not None]
    finite = all(bool(torch.isfinite(g).all().item()) for g in grads)
    if trainer.amp_enabled:
        # GradScaler skips the update itself when it found inf/nan and lowers the scale.
        scale_before = float(trainer.scaler.get_scale())
        trainer.scaler.step(trainer.optimizer)
        trainer.scaler.update()
        scale_after = float(trainer.scaler.get_scale())
        finite = finite and scale_after >= scale_before  # a lowered scale means the scaler skipped the step
        if scale_after < float(loop_cfg.amp_min_scale):
            trainer.scaler.update(float(loop_cfg.amp_min_scale))
    elif finite:
        trainer.optimizer.step()
    elif not loop_cfg.skip_non_finite_batches:
        raise ValueError("Pre-optimizer contract violation: non-finite gradient.")
    trainer.optimizer.zero_grad(set_to_none=True)
    return finite


def train_one_epoch(
    trainer: Any,
    batches: Iterable[dict[str, Any]],
    loop_cfg: LoopConfig,
    *,
    show_progress: bool = False,
    total_steps: int | None = None,
    epoch_label: str | None = None,
) -> dict[str, float]:
    trainer.model.train()
    trainer.runtime_graph.encoder.train()
    if show_progress and epoch_label:
        log_live(f"[train] {epoch_label} started ({total_steps or '?'} steps)")
    t_epoch0 = time.perf_counter()
    loss_total = 0.0
    metric_keys = ("pcc", "corr", "rmse", "prd", "mae", "snr", "snr_imp")
    metrics_accum: dict[str, float] = {k: 0.0 for k in metric_keys}
    if total_steps is None and hasattr(batches, "__len__"):
        total_steps = int(len(batches))  # type: ignore[arg-type]

    accum = max(1, int(loop_cfg.grad_accum_steps))
    pending = 0
    n_seen = 0
    n_skipped = 0
    n_skipped_steps = 0
    sse_mv = 0.0
    n_mv = 0
    trainer.optimizer.zero_grad(set_to_none=True)
    consecutive_skips = 0
    for step_idx, batch in enumerate(batches, start=1):
        if consecutive_skips >= int(loop_cfg.max_consecutive_skips):
            _, detail = parameters_finite(trainer)
            raise RuntimeError(
                f"Training diverged: {consecutive_skips} consecutive non-finite batches at step {step_idx} "
                f"({detail}). Lower --lr, check --amp, and do not use this run."
            )
        try:
            with autocast_context(trainer.device, enabled=loop_cfg.amp_enabled, dtype=loop_cfg.amp_dtype):
                outputs = trainer.forward_batch(batch, enforce_contracts=loop_cfg.contract_checks)
                loss = outputs["loss_total"]
        except ValueError as exc:
            # Keep long runs alive when a rare corruption sample explodes numerically.
            if loop_cfg.skip_non_finite_batches and "non-finite" in str(exc).lower():
                n_skipped += 1
                consecutive_skips += 1
                if show_progress:
                    step_label = f"{step_idx}/{total_steps}" if total_steps is not None else f"{step_idx}/?"
                    prefix = f"{epoch_label} " if epoch_label else ""
                    log_live(f"{prefix}Step {step_label} | skipped unstable batch ({exc})")
                continue
            raise

        if not bool(torch.isfinite(loss).item()):
            if loop_cfg.skip_non_finite_batches:
                n_skipped += 1
                consecutive_skips += 1
                if show_progress:
                    step_label = f"{step_idx}/{total_steps}" if total_steps is not None else f"{step_idx}/?"
                    prefix = f"{epoch_label} " if epoch_label else ""
                    log_live(f"{prefix}Step {step_label} | skipped non-finite loss")
                continue
            raise ValueError("Pre-optimizer contract violation: loss_total is non-finite.")
        consecutive_skips = 0
        trainer.backward_step(loss / accum)
        pending += 1
        if pending == accum:
            if not _optimizer_step(trainer, loop_cfg):
                n_skipped_steps += 1
                if show_progress:
                    log_live(f"{epoch_label or ''} Step {step_idx} | optimizer step skipped (non-finite gradients)")
            elif trainer.scheduler is not None and getattr(trainer, "scheduler_per_step", False):
                trainer.scheduler.step()
            pending = 0

        loss_total += float(loss.detach().cpu())
        sse, cnt = _rmse_mv_terms(outputs)
        sse_mv += sse
        n_mv += cnt
        m = compute_training_metrics(
            clean=outputs["clean_tensor"],
            reconstructed=outputs["reconstructed_tensor"],
            corrupted=outputs.get("corrupted_tensor"),
        )
        for k in metrics_accum:
            metrics_accum[k] += m[k]
        n_seen += 1
        if show_progress and loop_cfg.verbose_steps and (step_idx % max(1, int(loop_cfg.log_every_n_steps)) == 0):
            lr = float(trainer.optimizer.param_groups[0]["lr"])
            loss_val = float(loss.detach().cpu())
            if trainer.device.type == "cuda":
                gpu_mem_mb = torch.cuda.memory_allocated(device=trainer.device) / (1024.0 * 1024.0)
            else:
                gpu_mem_mb = 0.0
            step_label = f"{step_idx}/{total_steps}" if total_steps is not None else f"{step_idx}/?"
            prefix = f"{epoch_label} " if epoch_label else ""
            sec_step = (time.perf_counter() - t_epoch0) / step_idx
            eta = f" | ETA epoch {sec_step * (total_steps - step_idx) / 60:.1f} min" if total_steps else ""
            log_live(f"{prefix}Step {step_label} | loss={loss_val:.4f} | lr={lr:.2e} | gpu_mem={gpu_mem_mb:.0f} MB"
                     f" | {sec_step:.2f} s/step{eta}")

    if pending > 0 and not _optimizer_step(trainer, loop_cfg):
        n_skipped_steps += 1
    if n_seen == 0:
        raise RuntimeError("All training batches were skipped due to instability.")
    n = max(1, n_seen)
    return {
        "loss_total": loss_total / n,
        "skipped_batches": float(n_skipped),
        "skipped_optimizer_steps": float(n_skipped_steps),
        "rmse_mv": math.sqrt(sse_mv / max(1, n_mv)),
        **{k: v / n for k, v in metrics_accum.items()},
    }


def _accumulate_validation_metrics(
    m: dict[str, Any],
    metrics_accum: dict[str, float],
    metrics_counts: dict[str, int],
) -> None:
    """Fold one batch's validation metrics into running accumulators.

    Shared by the M-model and baseline evaluation loops so both aggregate
    identically (sum-keys summed, rate-keys derived later, others averaged).
    """
    for k, v in m.items():
        if not isinstance(v, (float, int)):
            continue
        fv = float(v)
        if k in EVALUATION_SUM_METRIC_KEYS:
            if math.isfinite(fv):
                metrics_accum[k] = metrics_accum.get(k, 0.0) + fv
            continue
        if k in EVALUATION_DERIVED_RATE_KEYS:
            continue
        if not math.isfinite(fv):
            continue
        metrics_accum[k] = metrics_accum.get(k, 0.0) + fv
        metrics_counts[k] = metrics_counts.get(k, 0) + 1


def _finalize_validation_metrics(
    metrics_accum: dict[str, float],
    metrics_counts: dict[str, int],
) -> dict[str, float]:
    averaged: dict[str, float] = {}
    for k, total in metrics_accum.items():
        if k in EVALUATION_SUM_METRIC_KEYS:
            averaged[k] = total
            continue
        count = metrics_counts.get(k, 0)
        averaged[k] = total / max(1, count)
    for rate_key, (num_key, den_key) in EVALUATION_DERIVED_RATE_KEYS.items():
        denom = averaged.get(den_key, 0.0)
        numer = averaged.get(num_key, 0.0)
        averaged[rate_key] = float(numer / denom) if denom > 0 else float("nan")
    return averaged


@torch.no_grad()
def evaluate_baseline_one_epoch(
    runtime_graph: Any,
    denoiser: Any,
    batches: Iterable[dict[str, Any]],
    loop_cfg: LoopConfig,
    *,
    eval_mode: str,
) -> dict[str, float]:
    """Evaluate a SOTA baseline denoiser on the SAME corruption + metric path.

    This does NOT touch the M0/M1/M2 encoder/Stage-4/Stage-6 models. For each
    batch it reuses the pipeline's Stage-2/Stage-3 to produce the identical
    anchored-normalized corrupted input and clean target, runs
    ``denoiser(stage3)``, and scores it with the same metric registry used for
    the M-models. This guarantees an apples-to-apples comparison.
    """
    registry_cfg = MetricRegistryConfig(
        fs_hz=float(loop_cfg.fs_hz),
        lead_index=int(loop_cfg.lead_index),
        peak_match_tolerance_ms=float(loop_cfg.peak_match_tolerance_ms),
        include_validation_advanced_metrics=bool(loop_cfg.include_validation_advanced_metrics),
        collect_morphology_diagnostics=bool(loop_cfg.collect_morphology_diagnostics),
    )
    metrics_accum: dict[str, float] = {}
    metrics_counts: dict[str, int] = {}
    n_seen = 0
    sse_mv = 0.0
    n_mv = 0
    for batch in batches:
        if "noise_split" not in batch:
            raise KeyError("Batch must carry 'noise_split' (train/val/test) for Stage 2 noise sampling.")
        clean = batch["clean_ecg"].to(device=runtime_graph.device, dtype=torch.float32)
        clean_mv, _s2, clean_norm, stage3, norm_median, norm_scale = runtime_graph._stage2_stage3(
            clean=clean,
            mode=str(batch.get("mode", eval_mode)),
            seed=batch_seed(batch),
            stage2_config=batch.get("stage2_config"),
            noise_split=str(batch["noise_split"]),
        )
        reconstructed = denoiser(stage3)
        if reconstructed.shape != clean_norm.shape:
            raise ValueError(
                f"Baseline output shape {tuple(reconstructed.shape)} != target {tuple(clean_norm.shape)}"
            )
        m = compute_validation_metrics(
            clean=clean_norm,
            reconstructed=reconstructed,
            corrupted=stage3,
            config=registry_cfg,
        )
        _accumulate_validation_metrics(m, metrics_accum, metrics_counts)
        sse, cnt = _rmse_mv_terms(
            {
                "reconstructed_tensor": reconstructed,
                "norm_scale": norm_scale,
                "norm_median": norm_median,
                "clean_raw_tensor": clean_mv,
            }
        )
        sse_mv += sse
        n_mv += cnt
        n_seen += 1
    if n_seen == 0:
        raise RuntimeError("No baseline evaluation batches were processed.")
    return {
        "loss_total": float("nan"),
        "skipped_batches": 0.0,
        "rmse_mv": math.sqrt(sse_mv / max(1, n_mv)),
        **_finalize_validation_metrics(metrics_accum, metrics_counts),
    }


@torch.no_grad()
def evaluate_one_epoch(
    trainer: Any,
    batches: Iterable[dict[str, Any]],
    loop_cfg: LoopConfig,
    *,
    show_progress: bool = False,
    total_steps: int | None = None,
    epoch_label: str | None = None,
) -> dict[str, float]:
    trainer.model.eval()
    trainer.runtime_graph.encoder.eval()
    loss_total = 0.0
    registry_cfg = MetricRegistryConfig(
        fs_hz=float(loop_cfg.fs_hz),
        lead_index=int(loop_cfg.lead_index),
        peak_match_tolerance_ms=float(loop_cfg.peak_match_tolerance_ms),
        include_validation_advanced_metrics=bool(loop_cfg.include_validation_advanced_metrics),
        collect_morphology_diagnostics=bool(loop_cfg.collect_morphology_diagnostics),
    )
    metrics_accum: dict[str, float] = {}
    metrics_counts: dict[str, int] = {}
    if total_steps is None and hasattr(batches, "__len__"):
        total_steps = int(len(batches))  # type: ignore[arg-type]
    if show_progress and epoch_label:
        log_live(f"[val] {epoch_label} started ({total_steps or '?'} steps)")
    n_seen = 0
    n_skipped = 0
    last_error: str | None = None
    sse_mv = 0.0
    n_mv = 0
    for step_idx, batch in enumerate(batches, start=1):
        try:
            outputs = trainer.forward_batch(batch, enforce_contracts=loop_cfg.contract_checks)
            loss = outputs["loss_total"]
        except ValueError as exc:
            if loop_cfg.skip_non_finite_batches and "non-finite" in str(exc).lower():
                n_skipped += 1
                last_error = str(exc)
                if show_progress:
                    step_label = f"{step_idx}/{total_steps}" if total_steps is not None else f"{step_idx}/?"
                    prefix = f"{epoch_label} " if epoch_label else ""
                    log_live(f"{prefix}Val step {step_label} | skipped unstable batch ({exc})")
                continue
            raise
        if not bool(torch.isfinite(loss).item()):
            if loop_cfg.skip_non_finite_batches:
                n_skipped += 1
                if show_progress:
                    step_label = f"{step_idx}/{total_steps}" if total_steps is not None else f"{step_idx}/?"
                    prefix = f"{epoch_label} " if epoch_label else ""
                    log_live(f"{prefix}Val step {step_label} | skipped non-finite loss")
                continue
            raise ValueError("Validation contract violation: loss_total is non-finite.")
        loss_total += float(loss.detach().cpu())
        sse, cnt = _rmse_mv_terms(outputs)
        sse_mv += sse
        n_mv += cnt
        m = compute_validation_metrics(
            clean=outputs["clean_tensor"],
            reconstructed=outputs["reconstructed_tensor"],
            corrupted=outputs.get("corrupted_tensor"),
            config=registry_cfg,
        )
        _accumulate_validation_metrics(m, metrics_accum, metrics_counts)
        n_seen += 1
        if show_progress and loop_cfg.verbose_steps and (step_idx % max(1, int(loop_cfg.log_every_n_steps)) == 0):
            step_label = f"{step_idx}/{total_steps}" if total_steps is not None else f"{step_idx}/?"
            prefix = f"{epoch_label} " if epoch_label else ""
            loss_val = float(loss.detach().cpu())
            morph_rate = m.get("morphology_success_rate")
            fid_rate = m.get("fiducial_success_rate")
            freq_rate = m.get("frequency_success_rate")
            beat_cov = m.get("beat_coverage_ratio")
            morph_msg = f" | morph_ok={float(morph_rate):.2f}" if isinstance(morph_rate, (float, int)) and math.isfinite(float(morph_rate)) else ""
            fid_msg = f" | fid_ok={float(fid_rate):.2f}" if isinstance(fid_rate, (float, int)) and math.isfinite(float(fid_rate)) else ""
            freq_msg = f" | freq_ok={float(freq_rate):.2f}" if isinstance(freq_rate, (float, int)) and math.isfinite(float(freq_rate)) else ""
            beat_msg = f" | beat_cov={float(beat_cov):.2f}" if isinstance(beat_cov, (float, int)) and math.isfinite(float(beat_cov)) else ""
            log_live(f"{prefix}Val step {step_label} | loss={loss_val:.4f}{morph_msg}{fid_msg}{freq_msg}{beat_msg}")

    if n_seen == 0:
        _, detail = parameters_finite(trainer)
        raise RuntimeError(
            "All validation batches were skipped due to instability "
            f"({n_skipped} skipped; {detail}; last error: {last_error!r})."
        )
    averaged = _finalize_validation_metrics(metrics_accum, metrics_counts)
    return {
        "loss_total": loss_total / max(1, n_seen),
        "skipped_batches": float(n_skipped),
        "rmse_mv": math.sqrt(sse_mv / max(1, n_mv)),
        **averaged,
    }

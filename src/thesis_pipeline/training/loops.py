from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import torch

from .autocast_utils import autocast_context
from .metrics import compute_batch_metrics
from .progress_log import log_live


@dataclass(frozen=True)
class LoopConfig:
    grad_clip_norm: float
    amp_enabled: bool
    amp_dtype: torch.dtype
    contract_checks: bool = True
    skip_non_finite_batches: bool = True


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
    loss_total = 0.0
    metrics_accum: dict[str, float] = {"mse": 0.0, "rmse": 0.0, "corr": 0.0, "pcc": 0.0, "prd": 0.0}
    if total_steps is None and hasattr(batches, "__len__"):
        total_steps = int(len(batches))  # type: ignore[arg-type]

    n_seen = 0
    n_skipped = 0
    for step_idx, batch in enumerate(batches, start=1):
        trainer.optimizer.zero_grad(set_to_none=True)
        try:
            with autocast_context(trainer.device, enabled=loop_cfg.amp_enabled, dtype=loop_cfg.amp_dtype):
                outputs = trainer.forward_batch(batch, enforce_contracts=loop_cfg.contract_checks)
                loss = outputs["loss_total"]
        except ValueError as exc:
            # Keep long runs alive when a rare corruption sample explodes numerically.
            if loop_cfg.skip_non_finite_batches and "non-finite" in str(exc).lower():
                n_skipped += 1
                if show_progress:
                    step_label = f"{step_idx}/{total_steps}" if total_steps is not None else f"{step_idx}/?"
                    prefix = f"{epoch_label} " if epoch_label else ""
                    log_live(f"{prefix}Step {step_label} | skipped unstable batch ({exc})")
                continue
            raise

        if not bool(torch.isfinite(loss).item()):
            if loop_cfg.skip_non_finite_batches:
                n_skipped += 1
                if show_progress:
                    step_label = f"{step_idx}/{total_steps}" if total_steps is not None else f"{step_idx}/?"
                    prefix = f"{epoch_label} " if epoch_label else ""
                    log_live(f"{prefix}Step {step_label} | skipped non-finite loss")
                continue
            raise ValueError("Pre-optimizer contract violation: loss_total is non-finite.")
        trainer.backward_step(loss)
        if loop_cfg.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainer.all_trainable_parameters(), max_norm=loop_cfg.grad_clip_norm)
        if loop_cfg.contract_checks:
            grad_tensors = [p.grad for p in trainer.all_trainable_parameters() if p.grad is not None]
            if grad_tensors and any(not bool(torch.isfinite(g).all().item()) for g in grad_tensors):
                if loop_cfg.skip_non_finite_batches:
                    n_skipped += 1
                    trainer.optimizer.zero_grad(set_to_none=True)
                    if show_progress:
                        step_label = f"{step_idx}/{total_steps}" if total_steps is not None else f"{step_idx}/?"
                        prefix = f"{epoch_label} " if epoch_label else ""
                        log_live(f"{prefix}Step {step_label} | skipped non-finite gradients")
                    continue
                raise ValueError("Pre-optimizer contract violation: non-finite gradient.")
        trainer.optimizer_step()
        if trainer.scheduler is not None:
            trainer.scheduler.step()

        loss_total += float(loss.detach().cpu())
        m = compute_batch_metrics(outputs["clean_tensor"], outputs["reconstructed_tensor"])
        for k in metrics_accum:
            metrics_accum[k] += m[k]
        n_seen += 1
        if show_progress:
            lr = float(trainer.optimizer.param_groups[0]["lr"])
            loss_val = float(loss.detach().cpu())
            if trainer.device.type == "cuda":
                gpu_mem_mb = torch.cuda.memory_allocated(device=trainer.device) / (1024.0 * 1024.0)
            else:
                gpu_mem_mb = 0.0
            step_label = f"{step_idx}/{total_steps}" if total_steps is not None else f"{step_idx}/?"
            prefix = f"{epoch_label} " if epoch_label else ""
            log_live(f"{prefix}Step {step_label} | loss={loss_val:.4f} | lr={lr:.2e} | gpu_mem={gpu_mem_mb:.0f} MB")

    if n_seen == 0:
        raise RuntimeError("All training batches were skipped due to instability.")
    n = max(1, n_seen)
    return {"loss_total": loss_total / n, "skipped_batches": float(n_skipped), **{k: v / n for k, v in metrics_accum.items()}}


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
    metrics_accum: dict[str, float] = {"mse": 0.0, "rmse": 0.0, "corr": 0.0, "pcc": 0.0, "prd": 0.0}
    if total_steps is None and hasattr(batches, "__len__"):
        total_steps = int(len(batches))  # type: ignore[arg-type]
    if show_progress and epoch_label:
        log_live(f"[val] {epoch_label} started ({total_steps or '?'} steps)")
    n_seen = 0
    n_skipped = 0
    for step_idx, batch in enumerate(batches, start=1):
        try:
            outputs = trainer.forward_batch(batch, enforce_contracts=loop_cfg.contract_checks)
            loss = outputs["loss_total"]
        except ValueError as exc:
            if loop_cfg.skip_non_finite_batches and "non-finite" in str(exc).lower():
                n_skipped += 1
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
        m = compute_batch_metrics(outputs["clean_tensor"], outputs["reconstructed_tensor"])
        for k in metrics_accum:
            metrics_accum[k] += m[k]
        n_seen += 1
        if show_progress:
            step_label = f"{step_idx}/{total_steps}" if total_steps is not None else f"{step_idx}/?"
            prefix = f"{epoch_label} " if epoch_label else ""
            loss_val = float(loss.detach().cpu())
            log_live(f"{prefix}Val step {step_label} | loss={loss_val:.4f}")

    if n_seen == 0:
        raise RuntimeError("All validation batches were skipped due to instability.")
    n = max(1, n_seen)
    return {"loss_total": loss_total / n, "skipped_batches": float(n_skipped), **{k: v / n for k, v in metrics_accum.items()}}

"""Train-to-convergence rules shared by every trainer (proposed models and baselines).

Standard protocol: linear warm-up, then the learning rate is halved when the
validation RMSE stops improving (plateau), and training stops when it has not improved for ``patience`` epochs
(early stopping) or the epoch cap / time budget is reached. The best-validation checkpoint is the result. The same
rule for every model means each one is trained to its own convergence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import math

import torch

PLATEAU_FACTOR = 0.5
PLATEAU_PATIENCE = 2  # epochs without improvement before the LR is halved
EARLY_STOP_PATIENCE = 5  # epochs without improvement before training stops
MIN_REL_IMPROVEMENT = 0.002  # an epoch counts as an improvement if val RMSE drops by more than 0.2 %
MIN_LR_RATIO = 0.01


class WarmupThenPlateau:
    min_ratio_tail = 0.01  # the annealing tail ends at 1 % of the LR it started from
    """Per-step linear warm-up, then per-epoch reduce-on-plateau. ``step()`` after each optimizer step,
    ``epoch_end(val_metric)`` after each validation. Checkpointable through state_dict / load_state_dict."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        *,
        factor: float = PLATEAU_FACTOR,
        patience: int = PLATEAU_PATIENCE,
        threshold: float = MIN_REL_IMPROVEMENT,
        min_lr_ratio: float = MIN_LR_RATIO,
    ) -> None:
        self.optimizer = optimizer
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.warmup_steps = max(0, int(warmup_steps))
        self.factor, self.patience, self.threshold, self.min_lr_ratio = float(factor), int(patience), float(threshold), float(min_lr_ratio)
        self.n_steps = 0
        self.scale = 1.0  # plateau multiplier
        self.best = float("inf")
        self.bad_epochs = 0
        self.anneal_total = 0  # > 0: cosine annealing tail in progress (see begin_anneal)
        self.anneal_done = 0
        self.anneal_start = 1.0
        self._apply()

    def begin_anneal(self, epochs: int) -> None:
        """Replace the plateau rule by a cosine decay of the LR scale from its current value to 1 % of it over ``epochs``."""
        self.anneal_total, self.anneal_done, self.anneal_start = int(epochs), 0, float(self.scale)
        self._apply()

    def _apply(self) -> None:
        warm = min(1.0, (self.n_steps + 1) / self.warmup_steps) if self.warmup_steps > 0 else 1.0
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base * warm * self.scale

    def step(self) -> None:
        self.n_steps += 1
        self._apply()

    def epoch_end(self, metric: float) -> None:
        if self.anneal_total > 0:
            self.anneal_done += 1
            frac = min(1.0, self.anneal_done / self.anneal_total)
            self.scale = self.anneal_start * (self.min_ratio_tail + (1.0 - self.min_ratio_tail) * 0.5 * (1.0 + math.cos(math.pi * frac)))
            self._apply()
            return
        if metric < self.best * (1.0 - self.threshold):
            self.best, self.bad_epochs = float(metric), 0
            return
        self.bad_epochs += 1
        if self.bad_epochs > self.patience:
            self.scale = max(self.min_lr_ratio, self.scale * self.factor)
            self.bad_epochs = 0
            self._apply()

    def state_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("base_lrs", "warmup_steps", "factor", "patience", "threshold",
                                              "min_lr_ratio", "n_steps", "scale", "best", "bad_epochs",
                                              "anneal_total", "anneal_done", "anneal_start")}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for k, v in state.items():
            setattr(self, k, v)
        self._apply()


@dataclass
class EarlyStopper:
    patience: int = EARLY_STOP_PATIENCE
    min_rel_improvement: float = MIN_REL_IMPROVEMENT
    best: float = float("inf")
    epochs_since_best: int = 0

    def update(self, metric: float) -> bool:
        """Record one epoch; True when training should stop."""
        if metric < self.best * (1.0 - self.min_rel_improvement):
            self.best, self.epochs_since_best = float(metric), 0
        else:
            self.epochs_since_best += 1
        return self.epochs_since_best >= self.patience

    def state_dict(self) -> dict[str, Any]:
        return {"patience": self.patience, "min_rel_improvement": self.min_rel_improvement, "best": self.best,
                "epochs_since_best": self.epochs_since_best}

    @classmethod
    def from_state(cls, state: dict[str, Any] | None, patience: int) -> "EarlyStopper":
        return cls(patience=patience) if not state else cls(**state)


def out_of_time(elapsed_s: float, last_epoch_s: float, budget_hours: float) -> bool:
    """True when another epoch would exceed the time budget (0 = no budget)."""
    return budget_hours > 0 and elapsed_s + 1.1 * last_epoch_s > budget_hours * 3600.0

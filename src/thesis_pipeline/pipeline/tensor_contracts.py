from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

Tensor = np.ndarray | torch.Tensor


def _is_torch(x: Any) -> bool:
    return isinstance(x, torch.Tensor)


def _to_shape(x: Tensor) -> tuple[int, ...]:
    if _is_torch(x):
        t = x
        return tuple(int(v) for v in t.shape)
    arr = np.asarray(x)
    return tuple(int(v) for v in arr.shape)


def _lead_count(x: Tensor) -> int:
    shape = _to_shape(x)
    if len(shape) == 2:
        return int(shape[1])
    if len(shape) == 3:
        return int(shape[2])
    raise ValueError(f"ECG tensor must be 2D (T,C) or 3D (B,T,C); got shape={shape}")


def _shape_tuple(x: Tensor) -> tuple[int, ...]:
    return _to_shape(x)


def _check_finite(name: str, x: Tensor) -> None:
    if _is_torch(x):
        if not bool(torch.isfinite(x).all().item()):
            raise ValueError(f"{name} contains non-finite values")
        return
    if not np.all(np.isfinite(np.asarray(x))):
        raise ValueError(f"{name} contains non-finite values")


@dataclass(frozen=True)
class Stage4Outputs:
    uncertainty_maps: Tensor
    corruption_probs: Tensor
    epistemic_scores: Tensor
    aleatoric_scores: Tensor
    film_gamma: Tensor
    film_beta: Tensor
    # Supervised reliability in [0, 1] (time-resolved), present only when the reliability head is enabled.
    reliability_lead: Tensor | None = None  # same layout as uncertainty_maps: (T, 12) or (B, T, 12)
    reliability_electrode: Tensor | None = None  # (T, 10) or (B, T, 10)

    def __post_init__(self) -> None:
        if _is_torch(self.uncertainty_maps):
            self._validate_torch()
        else:
            self._validate_numpy()
        self._validate_reliability()

    def _validate_reliability(self) -> None:
        u_shape = _to_shape(self.uncertainty_maps)
        for name, arr, width in (
            ("reliability_lead", self.reliability_lead, 12),
            ("reliability_electrode", self.reliability_electrode, 10),
        ):
            if arr is None:
                continue
            expected = (*u_shape[:-1], width)
            if _to_shape(arr) != expected:
                raise ValueError(f"{name} shape mismatch: expected {expected}, got {_to_shape(arr)}")
            _check_finite(name, arr)
            lo = float(arr.detach().min()) if _is_torch(arr) else float(np.min(arr))
            hi = float(arr.detach().max()) if _is_torch(arr) else float(np.max(arr))
            if lo < 0.0 or hi > 1.0:
                raise ValueError(f"{name} must be within [0,1]; got [{lo}, {hi}]")

    def _validate_numpy(self) -> None:
        u = np.asarray(self.uncertainty_maps, dtype=np.float32)
        cp = np.asarray(self.corruption_probs, dtype=np.float32)
        ep = np.asarray(self.epistemic_scores, dtype=np.float32)
        al = np.asarray(self.aleatoric_scores, dtype=np.float32)
        g = np.asarray(self.film_gamma, dtype=np.float32)
        b = np.asarray(self.film_beta, dtype=np.float32)

        if u.ndim not in (2, 3):
            raise ValueError(f"uncertainty_maps must be 2D/3D; got shape={u.shape}")
        _check_finite("uncertainty_maps", u)
        if float(np.min(u)) < 0.0:
            raise ValueError("uncertainty_maps must be non-negative")

        bsz = int(u.shape[0]) if u.ndim == 3 else None
        c = _lead_count(u)
        expected_shape = (c,) if bsz is None else (bsz, c)
        for name, arr in (("corruption_probs", cp), ("epistemic_scores", ep), ("aleatoric_scores", al), ("film_gamma", g), ("film_beta", b)):
            if tuple(arr.shape) != expected_shape:
                raise ValueError(f"{name} shape mismatch: expected {expected_shape}, got {arr.shape}")
            _check_finite(name, arr)

        if np.any(cp < 0.0) or np.any(cp > 1.0):
            raise ValueError("corruption_probs must be within [0,1]")
        if cp.ndim == 1:
            if float(np.abs(np.sum(cp) - 1.0)) > 1e-3:
                raise ValueError("corruption_probs must sum to 1")
        else:
            if np.any(np.abs(np.sum(cp, axis=1) - 1.0) > 1e-3):
                raise ValueError("corruption_probs must sum to 1 per sample")
        if np.any(g < 0.5) or np.any(g > 1.5):
            raise ValueError("film_gamma out of stable range [0.5, 1.5]")
        if np.any(np.abs(b) > 0.25):
            raise ValueError("film_beta out of stable range [-0.25, 0.25]")

    def _validate_torch(self) -> None:
        u = self.uncertainty_maps
        cp = self.corruption_probs
        ep = self.epistemic_scores
        al = self.aleatoric_scores
        g = self.film_gamma
        b = self.film_beta
        if u.ndim not in (2, 3):
            raise ValueError(f"uncertainty_maps must be 2D/3D; got shape={tuple(u.shape)}")
        _check_finite("uncertainty_maps", u)
        if bool((u < 0.0).any().item()):
            raise ValueError("uncertainty_maps must be non-negative")
        bsz = int(u.shape[0]) if u.ndim == 3 else None
        c = _lead_count(u)
        expected_shape = (c,) if bsz is None else (bsz, c)
        for name, arr in (("corruption_probs", cp), ("epistemic_scores", ep), ("aleatoric_scores", al), ("film_gamma", g), ("film_beta", b)):
            if tuple(arr.shape) != expected_shape:
                raise ValueError(f"{name} shape mismatch: expected {expected_shape}, got {tuple(arr.shape)}")
            _check_finite(name, arr)
        if bool(((cp < 0.0) | (cp > 1.0)).any().item()):
            raise ValueError("corruption_probs must be within [0,1]")
        if cp.ndim == 1:
            if abs(float(cp.sum().item()) - 1.0) > 1e-3:
                raise ValueError("corruption_probs must sum to 1")
        else:
            if bool((torch.abs(cp.sum(dim=1) - 1.0) > 1e-3).any().item()):
                raise ValueError("corruption_probs must sum to 1 per sample")
        if bool(((g < 0.5) | (g > 1.5)).any().item()):
            raise ValueError("film_gamma out of stable range [0.5, 1.5]")
        if bool((torch.abs(b) > 0.25).any().item()):
            raise ValueError("film_beta out of stable range [-0.25, 0.25]")


@dataclass(frozen=True)
class Stage5Inputs:
    ecg_tensor: Tensor
    uncertainty_outputs: Stage4Outputs

    def __post_init__(self) -> None:
        x = self.ecg_tensor
        shape = _shape_tuple(x)
        if len(shape) not in (2, 3):
            raise ValueError(f"ecg_tensor must be 2D/3D; got shape={shape}")
        _check_finite("ecg_tensor", x)
        if _lead_count(x) != _lead_count(self.uncertainty_outputs.uncertainty_maps):
            raise ValueError(
                "Stage5Inputs lead mismatch between ecg_tensor and uncertainty_outputs. "
                f"ecg={_shape_tuple(x)} uncertainty={_shape_tuple(self.uncertainty_outputs.uncertainty_maps)}"
            )
        u_shape = _shape_tuple(self.uncertainty_outputs.uncertainty_maps)
        if shape != u_shape:
            raise ValueError(f"ecg_tensor and uncertainty_maps must match exactly; got {shape} vs {u_shape}")

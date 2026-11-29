from __future__ import annotations

from contextlib import nullcontext

import torch


def build_grad_scaler(enabled: bool) -> torch.amp.GradScaler:
    return torch.amp.GradScaler("cuda", enabled=enabled)


def autocast_context(device: torch.device, enabled: bool, dtype: torch.dtype) -> torch.amp.autocast | nullcontext:
    if not enabled:
        return nullcontext()
    if device.type != "cuda":
        return nullcontext()
    return torch.amp.autocast(device_type="cuda", dtype=dtype)

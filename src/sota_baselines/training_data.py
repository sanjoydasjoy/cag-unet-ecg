"""Build single-lead 512-sample (noisy, clean) training pairs from Stage-2/3.

Both trainable baselines (CBAM-DAE port, DeScoD retrain) learn to map a corrupted
Stage-3 signal back to the Stage-3-normalized clean target. To guarantee the
baselines see the *identical* corruption + normalization as the M-models, we
generate their training pairs by running the pipeline's own Stage-2/Stage-3 and
slicing the result into single-lead, fixed-length windows.

Output convention: tensors of shape ``(N, L)`` (single-lead segments), where
``noisy`` comes from ``stage3_preprocessed`` and ``clean`` from
``clean_ecg_normalized`` (the exact M-model target).
"""

from __future__ import annotations

from typing import Any, Iterable

import torch
import torch.nn.functional as F

from thesis_pipeline.training.trainer import batch_seed


def _to_segments(x: torch.Tensor, segment_length: int) -> torch.Tensor:
    # x: (B, T, C) -> (B*C*n_seg, segment_length), reflect-padded to a multiple.
    b, t, c = x.shape
    seg = int(segment_length)
    pad = (-t) % seg
    if pad:
        # reflect-pad along time (F.pad reflect needs (B, C, T) layout)
        x = F.pad(x.permute(0, 2, 1), (0, pad), mode="reflect").permute(0, 2, 1)
    t2 = x.shape[1]
    x = x.permute(0, 2, 1).reshape(b * c, t2)  # (B*C, T2)
    return x.reshape(b * c, t2 // seg, seg).reshape(-1, seg)  # (N, seg)


def segment_pairs(
    clean_norm: torch.Tensor,
    stage3: torch.Tensor,
    segment_length: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (noisy_segments, clean_segments), each ``(N, segment_length)``."""
    noisy = _to_segments(stage3, segment_length)
    clean = _to_segments(clean_norm, segment_length)
    return noisy, clean


def generate_segment_dataset(
    runtime_graph: Any,
    batches: Iterable[dict[str, Any]],
    *,
    mode: str,
    segment_length: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Stage-2/3 over batches and collect all single-lead training segments."""
    noisy_all: list[torch.Tensor] = []
    clean_all: list[torch.Tensor] = []
    for batch in batches:
        if "noise_split" not in batch:
            raise KeyError("Batch must carry 'noise_split' (train/val/test) for Stage 2 noise sampling.")
        clean = batch["clean_ecg"].to(device=runtime_graph.device, dtype=torch.float32)
        (_craw, _s2, clean_norm, stage3, _med, _scl) = runtime_graph._stage2_stage3(
            clean=clean,
            mode=str(batch.get("mode", mode)),
            seed=batch_seed(batch),
            stage2_config=batch.get("stage2_config"),
            noise_split=str(batch["noise_split"]),
        )
        noisy, clean_seg = segment_pairs(clean_norm, stage3, segment_length)
        noisy_all.append(noisy.detach().cpu())
        clean_all.append(clean_seg.detach().cpu())
    if not noisy_all:
        raise RuntimeError("No training segments generated (check batches/paths).")
    return torch.cat(noisy_all, dim=0), torch.cat(clean_all, dim=0)

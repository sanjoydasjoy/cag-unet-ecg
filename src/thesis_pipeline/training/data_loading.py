"""Training-batch construction shared by every trainer (proposed models and trainable baselines).

All trainers draw clean_train through the same DataLoader order (seeded per epoch) and corrupt each record with the
same per-record seed rule (``record_seed``), so models and baselines see identical training inputs.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from thesis_pipeline.data.splits import noise_split_for
from thesis_pipeline.experiment.baff_batching import record_seed

TRAIN_SPLIT = "clean_train"


def collate_raw(samples: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "clean_ecg": torch.stack([s["clean_ecg"] for s in samples], dim=0),
        "ecg_ids": [int(s["ecg_id"]) for s in samples],
    }


def make_train_loader(dataset: Dataset, *, batch_size: int, num_workers: int, base_seed: int, epoch: int, pin_memory: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(num_workers),
        generator=torch.Generator().manual_seed(int(base_seed) * 1000 + int(epoch)),
        collate_fn=collate_raw,
        pin_memory=bool(pin_memory),
        drop_last=False,
    )


def train_batches(
    loader: DataLoader,
    *,
    base_seed: int,
    epoch: int,
    mode: str,
    stage2_config: dict[str, Any] | None,
    max_steps: int = 0,
) -> Iterator[dict[str, Any]]:
    """Attach per-record corruption seeds and the matching NSTDB noise segment to every training batch."""
    noise_split = noise_split_for(TRAIN_SPLIT)
    for step, item in enumerate(loader):
        if max_steps > 0 and step >= max_steps:
            return
        ids = item["ecg_ids"]
        seeds = [record_seed(TRAIN_SPLIT, i, base_seed, epoch) for i in ids]
        yield {
            "clean_ecg": item["clean_ecg"],
            "seed": seeds[0],
            "sample_seeds": seeds,
            "noise_split": noise_split,
            "mode": mode,
            "stage2_config": stage2_config,
            "ecg_ids": ids,
            "split": TRAIN_SPLIT,
            "epoch": epoch,
            "step": step,
        }

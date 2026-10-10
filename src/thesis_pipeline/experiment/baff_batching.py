"""Shared PTB-XL batch construction for train/eval runners."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch

from thesis_pipeline.data.ptbxl import read_clean_ecg_time_lead
from thesis_pipeline.data.splits import noise_split_for, resolve_split_name


def stable_seed(split: str, ecg_id: int, base_seed: int, epoch: int, step: int) -> int:
    payload = f"{split}:{ecg_id}:{base_seed}:{epoch}:{step}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def record_seed(split: str, ecg_id: int, base_seed: int, epoch: int) -> int:
    """Corruption seed for one record.

    Training records get fresh corruption every epoch. Validation/test records get the
    same corruption in every epoch and for every batch size, so checkpoint selection
    and evaluation compare models on identical inputs.
    """
    name = resolve_split_name(split)
    effective_epoch = int(epoch) if name == "clean_train" else 0
    return stable_seed(name, int(ecg_id), int(base_seed), effective_epoch, 0)


def record_path(row: Any, ptbxl_root: Path, fs: int) -> Path:
    rel = str(row["filename_lr"]) if fs == 100 else str(row["filename_hr"])
    return ptbxl_root / rel


def iter_ordered_batches(
    split_df,
    *,
    split_name: str,
    ptbxl_root: Path,
    fs: int,
    batch_size: int,
    base_seed: int,
    mode: str,
    stage2_config: dict[str, Any] | None,
    max_batches: int = 0,
) -> Iterator[dict[str, Any]]:
    """Lazily yield every record of ``split_df`` in manifest order (evaluation).

    Records are loaded one batch at a time; ``max_batches > 0`` truncates the pass.
    """
    noise_split = noise_split_for(split_name)
    ids = [int(i) for i in split_df.index]
    n_batches = (len(ids) + int(batch_size) - 1) // int(batch_size)
    if max_batches > 0:
        n_batches = min(n_batches, int(max_batches))
    for step in range(n_batches):
        chunk = ids[step * int(batch_size) : (step + 1) * int(batch_size)]
        signals = [
            read_clean_ecg_time_lead(record_path(split_df.loc[i], ptbxl_root, fs), expected_fs=fs)[0] for i in chunk
        ]
        seeds = [record_seed(split_name, i, base_seed, 0) for i in chunk]
        yield {
            "clean_ecg": torch.from_numpy(np.stack(signals, axis=0)),
            "seed": seeds[0],
            "sample_seeds": seeds,
            "noise_split": noise_split,
            "mode": mode,
            "stage2_config": stage2_config,
            "ecg_ids": chunk,
            "split": split_name,
            "epoch": 0,
            "step": step,
        }


def count_ordered_batches(n_records: int, batch_size: int, max_batches: int = 0) -> int:
    n = (int(n_records) + int(batch_size) - 1) // int(batch_size)
    return min(n, int(max_batches)) if max_batches > 0 else n


def sample_batches(
    split_df,
    *,
    split_name: str,
    ptbxl_root: Path,
    fs: int,
    batch_size: int,
    steps: int,
    base_seed: int,
    epoch: int,
    mode: str,
    stage2_config: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, int]]]:
    """Build ``steps`` randomly sampled batches with deterministic per-record corruption seeds."""
    batches: list[dict[str, Any]] = []
    seed_records: list[dict[str, int]] = []
    noise_split = noise_split_for(split_name)
    rng_epoch = np.random.default_rng(base_seed + epoch + (0 if resolve_split_name(split_name) == "clean_train" else 1000))

    for step in range(int(steps)):
        rows = split_df.sample(n=min(batch_size, len(split_df)), random_state=int(rng_epoch.integers(0, 1_000_000)))
        signals: list[np.ndarray] = []
        chosen_ids: list[int] = []
        seeds: list[int] = []
        for ecg_id, row in rows.iterrows():
            seed = record_seed(split_name, int(ecg_id), base_seed, epoch)
            try:
                clean, _fields = read_clean_ecg_time_lead(record_path(row, ptbxl_root, fs), expected_fs=fs)
            except ValueError:
                continue
            signals.append(clean)
            chosen_ids.append(int(ecg_id))
            seeds.append(int(seed))
            seed_records.append({"epoch": epoch, "step": step, "ecg_id": int(ecg_id), "seed": int(seed)})
        if not signals:
            continue
        batches.append(
            {
                "clean_ecg": torch.from_numpy(np.stack(signals, axis=0)),
                "seed": seeds[0],
                "sample_seeds": seeds,
                "noise_split": noise_split,
                "mode": mode,
                "stage2_config": stage2_config,
                "ecg_ids": chosen_ids,
                "split": split_name,
                "epoch": epoch,
                "step": step,
            }
        )
    return batches, seed_records

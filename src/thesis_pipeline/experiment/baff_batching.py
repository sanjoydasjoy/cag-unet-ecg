"""Shared PTB-XL batch construction for BAFF train/eval runners."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from thesis_pipeline.data.ptbxl import read_clean_ecg_time_lead


def stable_seed(split: str, ecg_id: int, base_seed: int, epoch: int, step: int) -> int:
    payload = f"{split}:{ecg_id}:{base_seed}:{epoch}:{step}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def record_path(row: Any, ptbxl_root: Path, fs: int) -> Path:
    rel = str(row["filename_lr"]) if fs == 100 else str(row["filename_hr"])
    return ptbxl_root / rel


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
    """Build runtime batches with deterministic per-record corruption seeds."""
    batches: list[dict[str, Any]] = []
    seed_records: list[dict[str, int]] = []
    rng_epoch = np.random.default_rng(base_seed + epoch + (0 if split_name == "train" else 1000))

    for step in range(int(steps)):
        rows = split_df.sample(n=min(batch_size, len(split_df)), random_state=int(rng_epoch.integers(0, 1_000_000)))
        signals: list[np.ndarray] = []
        chosen_ids: list[int] = []
        step_seed = None
        for ecg_id, row in rows.iterrows():
            seed = stable_seed(split_name, int(ecg_id), base_seed, epoch, step)
            try:
                clean, _fields = read_clean_ecg_time_lead(record_path(row, ptbxl_root, fs), expected_fs=fs)
            except ValueError:
                continue
            signals.append(clean)
            chosen_ids.append(int(ecg_id))
            seed_records.append({"epoch": epoch, "step": step, "ecg_id": int(ecg_id), "seed": seed})
            step_seed = seed if step_seed is None else step_seed
        if not signals:
            continue
        clean_batch = np.stack(signals, axis=0)
        batches.append(
            {
                "clean_ecg": torch.from_numpy(clean_batch),
                "seed": int(step_seed if step_seed is not None else base_seed),
                "mode": mode,
                "stage2_config": stage2_config,
                "ecg_ids": chosen_ids,
                "split": split_name,
                "epoch": epoch,
                "step": step,
            }
        )
    return batches, seed_records

"""Training-batch construction shared by every trainer (proposed models and trainable baselines).

All trainers draw clean_train through the same DataLoader order (seeded per epoch) and corrupt each record with the
same per-record seed rule (``record_seed``), so models and baselines see identical training inputs.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from thesis_pipeline.data.splits import noise_split_for
from thesis_pipeline.experiment.baff_batching import record_seed

TRAIN_SPLIT = "clean_train"


class PreparedTrainDataset(Dataset):
    """clean_train records with Stage 2 + device filter + Stage 3 computed INSIDE the DataLoader worker.

    The per-record work (~40 ms of NumPy/SciPy) is the training bottleneck; with ``num_workers > 0`` it now runs in
    parallel processes. The computation is the same function with the same per-record seed as the in-process path
    (``FailureAwarePhysioPipelineTorch._stage2_stage3``), so training inputs are bit-identical; only speed changes
    (tests/test_parallel_stage2.py). ``make_train_loader`` calls ``set_epoch`` before building each epoch's loader.
    """

    def __init__(
        self,
        base: Dataset,
        *,
        fs_hz: float,
        noise_pools_dir: Path,
        settings: Any,
        mode: str,
        stage2_config: dict[str, Any] | None,
        base_seed: int,
    ) -> None:
        self.base = base
        self.fs_hz = float(fs_hz)
        self.noise_pools_dir = Path(noise_pools_dir)
        self.settings = settings
        self.mode = str(mode)
        self.stage2_config = stage2_config
        self.base_seed = int(base_seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.base)  # type: ignore[arg-type]

    def __getitem__(self, index: int) -> dict[str, Any]:
        from thesis_pipeline.pipeline.runtime_graph import _run_stage2_stage3_numpy  # local: avoids an import cycle

        sample = self.base[index]
        ecg_id = int(sample["ecg_id"])
        seed = record_seed(TRAIN_SPLIT, ecg_id, self.base_seed, self.epoch)
        clean = sample["clean_ecg"]
        prepared = _run_stage2_stage3_numpy(
            clean.numpy() if isinstance(clean, torch.Tensor) else np.asarray(clean),
            fs_hz=self.fs_hz,
            noise_pools_dir=self.noise_pools_dir,
            mode=self.mode,
            seed=seed,
            noise_split=noise_split_for(TRAIN_SPLIT),
            stage2_config=self.stage2_config,
            settings=self.settings,
        )
        return {"clean_ecg": clean, "ecg_id": ecg_id, "seed": seed, "prepared": prepared}


def collate_raw(samples: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "clean_ecg": torch.stack([torch.as_tensor(s["clean_ecg"]) for s in samples], dim=0),
        "ecg_ids": [int(s["ecg_id"]) for s in samples],
    }
    if "prepared" in samples[0]:
        # Same dtypes as the in-process path: the six signals float32, targets float32, mask bool.
        arrays = [torch.as_tensor(np.stack([s["prepared"][k] for s in samples]), dtype=torch.float32) for k in range(6)]
        gts = [s["prepared"][6] for s in samples]
        gt = {
            "lead": torch.as_tensor(np.stack([g["lead"] for g in gts]), dtype=torch.float32),
            "electrode": torch.as_tensor(np.stack([g["electrode"] for g in gts]), dtype=torch.float32),
            "electrode_mask": torch.as_tensor([bool(g["electrode_available"]) for g in gts]),
        }
        out["prepared"] = (*arrays, gt)
        out["prepared_seeds"] = [int(s["seed"]) for s in samples]
    return out


def make_train_loader(dataset: Dataset, *, batch_size: int, num_workers: int, base_seed: int, epoch: int, pin_memory: bool) -> DataLoader:
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)  # workers copy the dataset when the loader is iterated, so this epoch is used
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
        if "prepared" in item and item["prepared_seeds"] != seeds:
            raise RuntimeError("Prepared batch was corrupted with other seeds (dataset epoch / base seed mismatch).")
        batch = {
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
        if "prepared" in item:
            batch["prepared"] = item["prepared"]
        yield batch

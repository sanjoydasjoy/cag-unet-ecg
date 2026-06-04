from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from thesis_pipeline.config import Paths, load_config
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead, split_by_official_folds

SplitName = Literal["train", "val", "test"]

_RAW_SAMPLE_KEYS = frozenset({"clean_ecg", "label", "ecg_id", "split"})

# Runtime lock: any reintroduction of Stage 2/3 fields must fail immediately.
_FORBIDDEN_DATASET_KEYS = (
    "stage2_corrupted",
    "corrupted_ecg",
    "norm_scale",
    "norm_median",
    "stage3",
    "latent_state",
    "stage2_corrupted_raw",
    "clean_ecg_raw",
    "clean_ecg_normalized",
    "stage3_preprocessed",
    "seed",
    "mode",
)


class PTBXLECGDataset(Dataset):
    """PTB-XL RAW loader only. Stages 2–7 run exclusively via runtime_graph."""

    def __init__(
        self,
        split: SplitName,
        paths: Paths | None = None,
        cfg: dict[str, Any] | None = None,
        fs_hz: int = 500,
        return_torch: bool = True,
    ) -> None:
        if paths is None or cfg is None:
            loaded_cfg, loaded_paths = load_config()
            cfg = cfg or loaded_cfg
            paths = paths or loaded_paths

        self.paths = paths
        self.split = split
        self.fs_hz = int(fs_hz)
        self.return_torch = bool(return_torch)
        self.cfg = cfg

        df = load_ptbxl_metadata(paths.ptbxl_database_csv)
        splits = split_by_official_folds(df)
        if split not in splits:
            raise ValueError(f"Unknown split: {split}")
        self.metadata = splits[split].copy()
        if self.metadata.empty:
            raise ValueError(f"PTB-XL split '{split}' is empty")

        self._records: list[tuple[int, Any]] = [(int(ecg_id), row) for ecg_id, row in self.metadata.iterrows()]

    def __len__(self) -> int:
        return len(self._records)

    def _record_base_path(self, row: Any) -> Path:
        rel = str(row["filename_lr"]) if self.fs_hz == 100 else str(row["filename_hr"])
        return self.paths.ptbxl_root / rel

    def _extract_label(self, row: Any) -> Any:
        if "scp_codes" in row:
            return row["scp_codes"]
        if "strat_fold" in row:
            return int(row["strat_fold"])
        return None

    def __getitem__(self, index: int) -> dict[str, Any]:
        ecg_id, row = self._records[index]
        clean_raw, _fields = read_clean_ecg_time_lead(self._record_base_path(row), expected_fs=self.fs_hz)
        clean_ecg: np.ndarray | torch.Tensor = clean_raw
        if self.return_torch:
            clean_ecg = torch.as_tensor(clean_raw, dtype=torch.float32)
        sample = {
            "clean_ecg": clean_ecg,
            "label": self._extract_label(row),
            "ecg_id": ecg_id,
            "split": self.split,
        }
        assert_raw_dataset_sample(sample)
        return sample


def assert_raw_dataset_sample(sample: dict[str, Any]) -> None:
    """Fail fast if dataset exposes Stage 2/3 fields or non-RAW tensors."""
    for key in _FORBIDDEN_DATASET_KEYS:
        assert key not in sample, f"Dataset leak detected: {key} found in output"

    keys = set(sample.keys())
    if keys != _RAW_SAMPLE_KEYS:
        extra = keys - _RAW_SAMPLE_KEYS
        missing = _RAW_SAMPLE_KEYS - keys
        raise AssertionError(
            f"Dataset sample keys must be exactly {_RAW_SAMPLE_KEYS}; extra={extra!r} missing={missing!r}"
        )

    clean = sample["clean_ecg"]
    if isinstance(clean, torch.Tensor):
        if clean.ndim != 2 or int(clean.shape[1]) != 12:
            raise AssertionError(f"clean_ecg must be (T, 12); got {tuple(clean.shape)}")
    else:
        arr = np.asarray(clean)
        if arr.ndim != 2 or int(arr.shape[1]) != 12:
            raise AssertionError(f"clean_ecg must be (T, 12); got {arr.shape}")

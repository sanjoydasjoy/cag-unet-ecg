from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from thesis_pipeline.pipeline.tensor_layout import assert_time_lead, to_time_lead


@dataclass(frozen=True)
class PTBXLSamplePaths:
    ecg_id: int
    lr_base: Path
    hr_base: Path


def load_ptbxl_metadata(database_csv: Path) -> pd.DataFrame:
    """Load PTB-XL ptbxl_database.csv as a DataFrame indexed by ecg_id."""
    df = pd.read_csv(database_csv, index_col="ecg_id")
    return df


def split_by_official_folds(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split PTB-XL by official folds: 1-8 train, 9 val, 10 test."""
    if "strat_fold" not in df.columns:
        raise ValueError("PTB-XL metadata missing 'strat_fold' column required for official split.")

    folds = df["strat_fold"].astype(int)
    return {
        "train": df[(folds >= 1) & (folds <= 8)].copy(),
        "val": df[folds == 9].copy(),
        "test": df[folds == 10].copy(),
    }


def iter_sample_paths(df: pd.DataFrame, ptbxl_root: Path) -> Iterable[PTBXLSamplePaths]:
    """Yield resolved waveform base paths (without .hea/.dat extension)."""
    if "filename_lr" not in df.columns or "filename_hr" not in df.columns:
        raise ValueError("Expected filename_lr and filename_hr columns in metadata")

    for ecg_id, row in df.iterrows():
        lr = ptbxl_root / str(row["filename_lr"])
        hr = ptbxl_root / str(row["filename_hr"])
        yield PTBXLSamplePaths(ecg_id=int(ecg_id), lr_base=lr, hr_base=hr)


def read_wfdb_signal(base_path: Path):
    """Read a WFDB record from base path (without extension).

    Returns: (signal, fields)

    Note: requires `wfdb`.
    """
    try:
        import wfdb  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("wfdb is required to read PTB-XL signals. Install `wfdb`.") from e

    sig, fields = wfdb.rdsamp(str(base_path))
    return sig, fields


def read_clean_ecg_time_lead(
    base_path: Path,
    *,
    expected_fs: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load WFDB record as canonical RAW clean ECG: (T, C), float32."""
    sig, fields = read_wfdb_signal(base_path)
    fs_hz = int(round(float(fields.get("fs", expected_fs or 0))))
    if expected_fs is not None and fs_hz != int(expected_fs):
        raise ValueError(f"Record fs={fs_hz} does not match expected_fs={expected_fs}")
    clean = np.asarray(to_time_lead(sig.astype(np.float32)), dtype=np.float32)
    assert_time_lead(clean, name="clean_ecg")
    return clean, fields

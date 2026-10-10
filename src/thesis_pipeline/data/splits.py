"""Frozen PTB-XL split manifests (RESEARCH_LOCK.md Section 4, data rules).

Manifests are CSV files of ``ecg_id`` written once by
``scripts/data/build_split_manifests.py`` and verified by SHA-256 on every load,
so a silently regenerated or edited split fails loudly.

Splits:
  clean_train      folds 1-8, no noise annotation, no pacemaker
  clean_val        fold 9,    no noise annotation, no pacemaker
  clean_test       fold 10,   no noise annotation, no pacemaker
  realnoise_test   fold 10,   >=1 noise annotation, no pacemaker
  electrode_problems_case_series  all folds, ``electrodes_problems`` annotated, no pacemaker
  realnoise_dev    folds 1-9, >=1 noise annotation, no pacemaker. TUNING ONLY: used to calibrate simulator
                   parameters and severity so that fold-10 ``realnoise_test`` stays untouched for the final test.
                   PTB-XL folds are patient-disjoint, so dev and test share no patients.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from thesis_pipeline.data.ptbxl_noise_annotations import build_noise_label_table

SPLIT_NAMES: tuple[str, ...] = (
    "clean_train",
    "clean_val",
    "clean_test",
    "realnoise_test",
    "electrode_problems_case_series",
    "realnoise_dev",
)
MANIFEST_INFO_FILE = "MANIFEST_INFO.json"

# Short aliases used by the training/evaluation scripts.
SPLIT_ALIASES: dict[str, str] = {"train": "clean_train", "val": "clean_val", "test": "clean_test"}

# NSTDB time segment that each data split may draw synthetic noise from.
_NOISE_SPLIT_FOR: dict[str, str] = {
    "clean_train": "train",
    "clean_val": "val",
    "clean_test": "test",
    "realnoise_test": "test",
    "electrode_problems_case_series": "test",
    "realnoise_dev": "val",
}


def resolve_split_name(name: str) -> str:
    resolved = SPLIT_ALIASES.get(name, name)
    if resolved not in SPLIT_NAMES:
        raise ValueError(f"Unknown split '{name}'. Expected one of {SPLIT_NAMES} or aliases {tuple(SPLIT_ALIASES)}.")
    return resolved


def noise_split_for(name: str) -> str:
    """NSTDB noise segment (train/val/test) matching a data split or alias."""
    return _NOISE_SPLIT_FOR[resolve_split_name(name)]
_MANIFEST_COLUMNS = ("ecg_id", "patient_id", "strat_fold", "filename_hr")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_split_frames(metadata: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Derive every split from PTB-XL metadata (indexed by ``ecg_id``)."""
    labels = build_noise_label_table(metadata)
    folds = metadata["strat_fold"].astype(int)
    noisy = labels["any_noise_flag"].astype(bool)
    pacemaker = labels["pacemaker"].astype(bool)
    electrode = labels["electrodes_problems_flag"].astype(bool)
    clean = ~noisy & ~pacemaker

    masks = {
        "clean_train": clean & folds.between(1, 8),
        "clean_val": clean & (folds == 9),
        "clean_test": clean & (folds == 10),
        "realnoise_test": noisy & ~pacemaker & (folds == 10),
        "electrode_problems_case_series": electrode & ~pacemaker,
        "realnoise_dev": noisy & ~pacemaker & folds.between(1, 9),
    }
    frames: dict[str, pd.DataFrame] = {}
    for name in SPLIT_NAMES:
        sub = metadata.loc[masks[name].reindex(metadata.index).to_numpy()]
        out = sub.reset_index()[list(_MANIFEST_COLUMNS)].copy()
        out["ecg_id"] = out["ecg_id"].astype(int)
        out["patient_id"] = out["patient_id"].astype(int)
        out["strat_fold"] = out["strat_fold"].astype(int)
        frames[name] = out.sort_values("ecg_id").reset_index(drop=True)
    return frames


def write_split_manifests(metadata: pd.DataFrame, splits_dir: Path, *, overwrite: bool = False) -> dict[str, dict]:
    """Write all manifests plus ``MANIFEST_INFO.json``. Refuses to overwrite unless asked."""
    splits_dir = Path(splits_dir)
    info_path = splits_dir / MANIFEST_INFO_FILE
    if info_path.exists() and not overwrite:
        raise FileExistsError(
            f"Split manifests already exist in {splits_dir}. They are frozen; "
            "pass overwrite=True only with explicit approval recorded in RESEARCH_LOCK.md."
        )
    splits_dir.mkdir(parents=True, exist_ok=True)
    frames = compute_split_frames(metadata)
    info: dict[str, dict] = {}
    for name, frame in frames.items():
        path = splits_dir / f"{name}.csv"
        frame.to_csv(path, index=False, lineterminator="\n")
        info[name] = {"file": path.name, "n_records": int(len(frame)), "sha256": _sha256(path)}
    _check_disjoint(frames)
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def _check_disjoint(frames: dict[str, pd.DataFrame]) -> None:
    primary = ("clean_train", "clean_val", "clean_test", "realnoise_test", "realnoise_dev")
    seen: dict[int, str] = {}
    for name in primary:
        for ecg_id in frames[name]["ecg_id"]:
            other = seen.get(int(ecg_id))
            if other is not None:
                raise AssertionError(f"ecg_id {ecg_id} appears in both {other} and {name}")
            seen[int(ecg_id)] = name
    train_patients = set(frames["clean_train"]["patient_id"])
    for name in ("clean_val", "clean_test", "realnoise_test"):
        overlap = train_patients & set(frames[name]["patient_id"])
        if overlap:
            raise AssertionError(f"{len(overlap)} patients shared between clean_train and {name}")
    shared = set(frames["realnoise_dev"]["patient_id"]) & set(frames["realnoise_test"]["patient_id"])
    if shared:
        raise AssertionError(f"{len(shared)} patients shared between realnoise_dev and realnoise_test")


def add_manifest(metadata: pd.DataFrame, splits_dir: Path, name: str) -> dict:
    """Add ONE new manifest to an existing frozen set without touching the others (refuses to overwrite)."""
    splits_dir = Path(splits_dir)
    info_path = splits_dir / MANIFEST_INFO_FILE
    if not info_path.exists():
        raise FileNotFoundError(f"{info_path} missing; build the frozen manifests first.")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if name in info:
        raise FileExistsError(f"Manifest '{name}' already exists and is frozen.")
    frames = compute_split_frames(metadata)
    if name not in frames:
        raise ValueError(f"Unknown manifest '{name}'. Expected one of {SPLIT_NAMES}.")
    # Re-derive the whole set to run the disjointness checks against the existing, unmodified manifests.
    existing = {n: load_split_manifest(splits_dir, n) for n in info if n in frames}
    _check_disjoint({**existing, name: frames[name]} if len(existing) == len(info) else frames)
    path = splits_dir / f"{name}.csv"
    frames[name].to_csv(path, index=False, lineterminator="\n")
    info[name] = {"file": path.name, "n_records": int(len(frames[name])), "sha256": _sha256(path)}
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info[name]


def load_split_manifest(splits_dir: Path, name: str) -> pd.DataFrame:
    """Load one manifest (name or alias) after verifying its SHA-256 against ``MANIFEST_INFO.json``."""
    name = resolve_split_name(name)
    splits_dir = Path(splits_dir)
    info_path = splits_dir / MANIFEST_INFO_FILE
    if not info_path.exists():
        raise FileNotFoundError(
            f"Missing {info_path}. Build manifests once with scripts/data/build_split_manifests.py."
        )
    info = json.loads(info_path.read_text(encoding="utf-8"))
    entry = info.get(name)
    if entry is None:
        raise KeyError(f"Split '{name}' not listed in {info_path}")
    path = splits_dir / entry["file"]
    digest = _sha256(path)
    if digest != entry["sha256"]:
        raise RuntimeError(f"Split manifest {path} was modified (sha256 {digest} != {entry['sha256']}).")
    frame = pd.read_csv(path)
    if len(frame) != int(entry["n_records"]):
        raise RuntimeError(f"Split manifest {path} has {len(frame)} rows, expected {entry['n_records']}.")
    return frame


def select_split_metadata(metadata: pd.DataFrame, splits_dir: Path, name: str) -> pd.DataFrame:
    """Return the PTB-XL metadata rows (indexed by ``ecg_id``) belonging to a frozen split."""
    ids = load_split_manifest(splits_dir, name)["ecg_id"].astype(int).tolist()
    missing = [i for i in ids if i not in metadata.index]
    if missing:
        raise KeyError(f"{len(missing)} manifest ecg_ids not in PTB-XL metadata (first: {missing[:5]})")
    return metadata.loc[ids].copy()

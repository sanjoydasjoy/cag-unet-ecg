from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Paths:
    project_root: Path
    data_dir: Path
    outputs_dir: Path
    noise_pools_dir: Path
    splits_dir: Path
    ptbxl_root: Path
    ptbxl_database_csv: Path
    ptbxl_scp_csv: Path
    ptbxl_records_file: Path
    ptbxl_sha256sums_file: Path


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} is not a YAML mapping")
    return data


def resolve_paths(config: dict[str, Any], project_root: Path) -> Paths:
    project = config.get("project", {})
    data_dir = project_root / Path(project.get("data_dir", "data"))
    outputs_dir = project_root / Path(project.get("outputs_dir", "outputs"))
    noise_pools_dir = project_root / Path(project.get("noise_pools_dir", "data/noise_pools"))
    splits_dir = project_root / Path(project.get("splits_dir", "data/splits"))

    ptbxl = config.get("datasets", {}).get("ptbxl", {})
    # THESIS_PTBXL_ROOT lets Kaggle/CI point at PTB-XL without editing the config.
    env_root = os.environ.get("THESIS_PTBXL_ROOT")
    ptbxl_root = Path(env_root) if env_root else project_root / Path(ptbxl["root"])

    return Paths(
        project_root=project_root,
        data_dir=data_dir,
        outputs_dir=outputs_dir,
        noise_pools_dir=noise_pools_dir,
        splits_dir=splits_dir,
        ptbxl_root=ptbxl_root,
        ptbxl_database_csv=ptbxl_root / Path(ptbxl.get("database_csv", "ptbxl_database.csv")),
        ptbxl_scp_csv=ptbxl_root / Path(ptbxl.get("scp_csv", "scp_statements.csv")),
        ptbxl_records_file=ptbxl_root / Path(ptbxl.get("records_file", "RECORDS")),
        ptbxl_sha256sums_file=ptbxl_root / Path(ptbxl.get("sha256sums_file", "SHA256SUMS.txt")),
    )


def load_config(project_root: Path | None = None) -> tuple[dict[str, Any], Paths]:
    """Load `configs/default.yaml` and resolve canonical dataset paths."""
    root = project_root or Path(__file__).resolve().parents[2]
    cfg_path = root / "configs" / "default.yaml"
    cfg = load_yaml(cfg_path)
    paths = resolve_paths(cfg, root)
    return cfg, paths

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Stage2ExperimentLayout:
    root: Path
    checkpoints: Path
    runs: Path
    logs: Path
    manifests: Path
    figures: Path
    metrics: Path
    debug_tensors: Path
    ablations: Path
    seed_registry: Path
    protocol_exports: Path
    benchmark_snapshots: Path


def ensure_stage2_layout(outputs_root: Path) -> Stage2ExperimentLayout:
    base = outputs_root / "stage2"
    paths = {
        "root": base,
        "checkpoints": base / "checkpoints",
        "runs": base / "runs",
        "logs": base / "logs",
        "manifests": base / "manifests",
        "figures": base / "figures",
        "metrics": base / "metrics",
        "debug_tensors": base / "debug_tensors",
        "ablations": base / "ablations",
        "seed_registry": base / "seed_registry",
        "protocol_exports": base / "protocol_exports",
        "benchmark_snapshots": base / "benchmark_snapshots",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return Stage2ExperimentLayout(**paths)

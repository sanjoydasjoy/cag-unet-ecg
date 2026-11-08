"""Count Stage 4 + 5 + 6 parameters for every model variant, backbone, width and reliability setting.

Only modules a variant actually uses are built, so these counts are the real capacities.

Usage (from ecg_thesis/):  python scripts/diagnostics/count_model_params.py
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch, build_reconstruction_head  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402


def count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def main() -> None:
    print(f"{'backbone':<8} {'width':>5} {'rel':>4} {'variant':<7} {'Stage4':>9} {'Stage5':>9} {'Stage6':>8} {'Total':>9}")
    for backbone in ("v1", "v2", "u1"):
        for width in (128, 192, 256):
            for rel in (False, True):
                settings = dataclasses.replace(RuntimeSettings(), backbone=backbone, d_model=width, reliability_head=rel)
                for variant in ("m0", "m1", "m2"):
                    graph = FailureAwarePhysioPipelineTorch(
                        fs_hz=500.0, noise_pools_dir=Path("data/noise_pools"), device=torch.device("cpu"),
                        model_variant=variant, settings=settings,
                    )
                    head = build_reconstruction_head(settings, variant)
                    s4, s5, s6 = count(graph.stage4_model), count(graph.encoder), count(head)
                    print(f"{backbone:<8} {width:>5} {str(rel)[0]:>4} {variant.upper():<7} "
                          f"{s4/1e3:>8.1f}K {s5/1e3:>8.1f}K {s6/1e3:>7.1f}K {(s4+s5+s6)/1e3:>8.1f}K")


if __name__ == "__main__":
    main()

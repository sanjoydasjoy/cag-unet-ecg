"""
Conceptual block diagram for Stage 4 (MC Dropout uncertainty estimation).
Plain-English, paper-ready figure (no PyTorch syntax).
V2: Integrated Rich Academic Palette + Downstream Handoffs.

Exports: SVG + 600 DPI PNG
Requires: pip install graphviz  +  Graphviz system install (dot on PATH).
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import graphviz

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_STAGE4_PATH = _PROJECT_ROOT / "src" / "models" / "stage4_uncertainty.py"

OUTPUT_STEM = "stage4_conceptual_flow_v2"
NUM_PASSES = 5

# V2: Rich Academic Palette (High Contrast, Premium Look)
C_BG = "#FDFDFD"
C_TEXT = "#1A1A1A"
C_EDGE = "#8B95A5" 

C_INPUT = "#9B2915"      # Deep Crimson / Terracotta
C_CNN = "#1D3557"        # Deep Navy Blue
C_STACK = "#457B9D"      # Steel Blue
C_VAR = "#2A9D8F"        # Rich Teal
C_LOSS = "#E63946"       # Warning Red for Loss
C_DOWNSTREAM = "#6C7A89" # Slate for downstream handoffs

_FONT = "Helvetica"


def _ensure_dot_on_path() -> None:
    if shutil.which("dot"):
        return
    for candidate in (
        r"C:\Program Files\Graphviz\bin",
        r"C:\Program Files (x86)\Graphviz\bin",
    ):
        if (Path(candidate) / "dot.exe").is_file():
            os.environ["PATH"] = str(candidate) + os.pathsep + os.environ.get("PATH", "")
            return
    raise RuntimeError(
        "Graphviz 'dot' executable not found. Install Graphviz "
        "(e.g. winget install Graphviz.Graphviz) and ensure dot is on PATH."
    )


def _box(label: str, fill: str, *, fontcolor: str = "#FFFFFF") -> dict[str, str]:
    return {
        "label": label,
        "shape": "box",
        "style": "rounded,filled",
        "fillcolor": fill,
        "fontcolor": fontcolor,
        "color": C_EDGE,
        "penwidth": "1.5",
        "fontname": _FONT,
        "fontsize": "13",
        "margin": "0.25,0.15", # Increased padding to ensure text never touches borders
    }


def validate_stage4_exists() -> None:
    text = _STAGE4_PATH.read_text(encoding="utf-8")
    if "class Stage4MCUncertaintyEstimator" not in text:
        raise AssertionError("stage4_uncertainty.py missing Stage4MCUncertaintyEstimator")


def build_graph() -> graphviz.Digraph:
    g = graphviz.Digraph(
        name="stage4_conceptual_flow",
        engine="dot",
        graph_attr={
            "rankdir": "TB",
            "splines": "ortho",
            "bgcolor": C_BG,
            "pad": "0.4",
            "nodesep": "0.6",
            "ranksep": "0.6",
            "dpi": "600",
            "fontname": _FONT,
            "fontsize": "13",
        },
        edge_attr={
            "color": "#4A5568",
            "penwidth": "1.8",
            "arrowsize": "0.8",
            "fontname": _FONT,
            "fontsize": "12",
            "fontcolor": C_TEXT,
        },
    )

    g.node(
        "title",
        label="Stage 4: Monte Carlo Dropout Uncertainty Estimation",
        shape="plaintext",
        fontname=_FONT,
        fontsize="16",
        fontcolor=C_TEXT,
    )

    # Required conceptual nodes
    g.node("input", **_box("Normalized Corrupted ECG", C_INPUT))
    g.node("scout", **_box("Scout CNN\n(Active MC Dropout)", C_CNN))
    
    # THE DUMMY NODE HACK: Prevents text-line collision
    g.node(
        "mc_label", 
        label=f"S = {NUM_PASSES} Stochastic Passes", 
        shape="plaintext", 
        fontname=_FONT, 
        fontsize="12", 
        fontcolor=C_TEXT
    )
    
    g.node("stacked", **_box("Stacked Predictions", C_STACK))

    # Mean branch
    g.node("mean", **_box("Calculate Mean", C_CNN))
    g.node("rough", **_box("Rough Clean Prediction", C_CNN))
    g.node("clean", **_box("Clean Target ECG", C_INPUT))
    g.node("mse", **_box("MSE Loss", C_LOSS))

    # Variance branch
    g.node("var", **_box("Calculate Variance", C_VAR))
    g.node("inst", **_box("Instance Normalization", C_VAR))
    g.node("uncertainty", **_box("Epistemic Uncertainty Map", C_VAR))

    # Downstream / Handoffs (New Content)
    g.node("global_loss", **_box("To Stage 7 Global Loss", C_DOWNSTREAM))
    g.node("stage5_film", **_box("To Stage 5 FiLM Conditioning", C_DOWNSTREAM))

    # Top-down flow
    g.edge("title", "input", style="invis", weight="5")
    g.edge("input", "scout")
    
    # Flow through the dummy node
    g.edge("scout", "mc_label", arrowhead="none")
    g.edge("mc_label", "stacked")

    # Split from stacked predictions
    g.edge("stacked", "mean", color=C_CNN)
    g.edge("stacked", "var", color=C_VAR)

    # Mean path
    g.edge("mean", "rough", color=C_CNN)
    g.edge("rough", "mse", color=C_LOSS)
    g.edge("clean", "mse", color=C_INPUT)
    g.edge("mse", "global_loss", color=C_LOSS, style="dashed") # Dashed to indicate handoff

    # Variance path
    g.edge("var", "inst", color=C_VAR)
    g.edge("inst", "uncertainty", color=C_VAR)
    g.edge("uncertainty", "stage5_film", color=C_VAR, style="dashed") # Dashed to indicate handoff

    # Alignment constraints
    with g.subgraph() as split:
        split.attr(rank="same")
        split.node("mean")
        split.node("var")

    with g.subgraph() as mse_row:
        mse_row.attr(rank="same")
        mse_row.node("clean")
        mse_row.node("mse")

    with g.subgraph() as handoff_row:
        handoff_row.attr(rank="same")
        handoff_row.node("global_loss")
        handoff_row.node("stage5_film")

    return g


def export(out_dir: Path) -> dict[str, Path]:
    _ensure_dot_on_path()
    validate_stage4_exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    dot = build_graph()
    base = out_dir / OUTPUT_STEM
    dot.save(str(base.with_suffix(".dot")))
    return {fmt: Path(dot.render(str(base), format=fmt, cleanup=False)) for fmt in ("svg", "png")}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Stage 4 conceptual flowchart (Graphviz)")
    ap.add_argument("--out-dir", default=str(_PROJECT_ROOT / "outputs" / "stage4" / "diagrams"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    archive = _PROJECT_ROOT / "outputs" / "stage4" / "scripts"
    archive.mkdir(parents=True, exist_ok=True)

    paths = export(out_dir)
    shutil.copy2(Path(__file__), archive / Path(__file__).name)
    print("Stage 4 conceptual flowchart generated (Q1 Compliant V2):")
    for fmt, p in paths.items():
        print(f"  [{fmt.upper()}] {p.resolve()}")


if __name__ == "__main__":
    main()
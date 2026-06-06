"""
Implementation-level forward() computational flow diagram for Stage 4 scout training.

- Graphviz layout (no coordinates), orthogonal routing.
- Algorithmic view of Stage4MCUncertaintyEstimator forward pass.
- Includes the explicit supervised scout loss integration.
- Upgraded to V2 Deep Academic Palette with clean box rendering.

Exports: SVG + 600 DPI PNG
Requires: pip install graphviz  +  Graphviz system install (dot on PATH).
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import graphviz

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_STAGE4_PATH = _PROJECT_ROOT / "src" / "models" / "stage4_uncertainty.py"
_EST_PATH = _PROJECT_ROOT / "src" / "thesis_pipeline" / "uncertainty" / "estimator.py"
_RT_PATH = _PROJECT_ROOT / "src" / "thesis_pipeline" / "pipeline" / "runtime_graph.py"

OUTPUT_STEM = "stage4_forward_flow_v2"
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
C_GLOBAL = "#6C7A89"     # Slate for global downstream

_FONT = "Helvetica"
_NODE_FS = "12"
_TITLE_FS = "16"


def _ensure_dot_on_path() -> None:
    if shutil.which("dot"):
        return
    for candidate in (
        r"C:\Program Files\Graphviz\bin",
        r"C:\Program Files (x86)\Graphviz\bin",
    ):
        dot_exe = Path(candidate) / "dot.exe"
        if dot_exe.is_file():
            os.environ["PATH"] = str(candidate) + os.pathsep + os.environ.get("PATH", "")
            return
    raise RuntimeError(
        "Graphviz 'dot' executable not found. Install Graphviz "
        "(e.g. winget install Graphviz.Graphviz) and ensure dot is on PATH."
    )


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _box(title: str, lines: list[str], fill: str, *, fontcolor: str = "#FFFFFF") -> dict[str, str]:
    """Generates a crisp, rounded box with a bold title and smaller body text."""
    body = "".join(f"<TR><TD ALIGN='CENTER'><FONT POINT-SIZE='11'>{_esc(x)}</FONT></TD></TR>" for x in lines)
    label = (
        f"<<TABLE BORDER='0' CELLBORDER='0' CELLSPACING='0' CELLPADDING='2'>"
        f"<TR><TD ALIGN='CENTER'><FONT POINT-SIZE='13'><B>{_esc(title)}</B></FONT></TD></TR>"
        f"{body}"
        f"</TABLE>>"
    )
    
    return {
        "label": label,
        "shape": "box",
        "style": "rounded,filled",
        "fillcolor": fill,
        "fontcolor": fontcolor,
        "color": C_EDGE,
        "penwidth": "1.5",
        "fontname": _FONT,
        "margin": "0.2,0.15",
    }


def validate_code_truth() -> None:
    s4 = _STAGE4_PATH.read_text(encoding="utf-8")
    if "class Stage4MCUncertaintyEstimator" not in s4:
        raise AssertionError("stage4_uncertainty.py missing Stage4MCUncertaintyEstimator")
    for needle in (
        "preds.append(self.backbone(x_cf))",
        "stacked = torch.stack(preds, dim=0)",
        "mean_cf = torch.mean(stacked, dim=0)",
        "var_cf = torch.var(stacked, dim=0, unbiased=False)",
        "denom = torch.mean(var_cf, dim=(1, 2), keepdim=True) + self.eps",
        "var_cf = var_cf / denom",
        "1.0 - torch.exp(-torch.clamp(var_cf, min=0.0))",
    ):
        if needle not in s4:
            raise AssertionError(f"Stage4 forward mismatch: missing {needle!r}")

    est = _EST_PATH.read_text(encoding="utf-8")
    if "last_scout_loss" not in est or "mc_out.rough_prediction" not in est:
        raise AssertionError("Estimator missing supervised scout loss plumbing (last_scout_loss / rough_prediction).")

    rt = _RT_PATH.read_text(encoding="utf-8")
    if "\"loss_stage4_scout\"" not in rt:
        raise AssertionError("runtime_graph missing loss_stage4_scout in Stage7 loss dict.")


def build_graph() -> graphviz.Digraph:
    g = graphviz.Digraph(
        name="stage4_forward_flow",
        engine="dot",
        graph_attr={
            "rankdir": "TB",
            "splines": "ortho",
            "bgcolor": C_BG,
            "pad": "0.3",
            "nodesep": "0.5",
            "ranksep": "0.5",
            "dpi": "600",
            "fontname": _FONT,
            "fontsize": _NODE_FS,
            "compound": "true",
        },
        edge_attr={
            "color": "#4A5568",
            "penwidth": "1.5",
            "arrowsize": "0.8",
            "fontname": _FONT,
            "fontsize": "11",
            "fontcolor": C_TEXT,
        },
    )

    g.node(
        "title",
        label="Stage 4: forward() computational flow (Supervised Scout)",
        shape="plaintext",
        fontname=_FONT,
        fontsize=_TITLE_FS,
        fontcolor=C_TEXT,
    )

    g.node("x_corrupt", **_box("Input", ["x_corrupt (normalized corrupted ECG)"], C_INPUT))

    g.node(
        "backbone",
        **_box("Stage4ScoutCNN", ["Lightweight 1D CNN", "Dropout remains active during MC sampling"], C_CNN)
    )

    # MC Loop Cluster
    with g.subgraph(name="cluster_mc") as mc:
        mc.attr(
            label=f"MC loop (S = {NUM_PASSES})",
            style="rounded,dashed",
            color=C_CNN,
            fontcolor=C_CNN,
            fontsize="12",
            fontname=_FONT,
            labeljust="l",
            penwidth="1.5",
            margin="15"
        )
        mc.node(
            "loop",
            **_box("MC Sampling", ["Repeat S stochastic forward passes", "Collect S predictions"], C_CNN)
        )

    g.node("stack", **_box("Stacked Predictions", ["Combine S predictions"], C_STACK))

    # Bifurcation
    g.node("mean", **_box("Mean", ["Average across S samples"], C_CNN))
    g.node("rough", **_box("Rough Clean Prediction", ["Mean prediction"], C_CNN))
    g.node("clean", **_box("Clean Target ECG", ["Clean ECG in Stage 3 normalized space"], C_INPUT))
    
    g.node(
        "l_stage4",
        **_box("L_stage4 (Scout Supervision)", ["MSE: rough prediction vs clean target"], C_LOSS)
    )

    g.node("var", **_box("Variance", ["Variance across S samples"], C_VAR))
    g.node(
        "inst",
        **_box("Instance Normalization", ["Bounded mapping to a stable uncertainty map"], C_VAR)
    )
    g.node("u_map", **_box("Epistemic Uncertainty Map", ["Used for FiLM conditioning downstream"], C_VAR))

    g.node(
        "l_total",
        **_box("L_total", ["Stage 7 reconstruction loss terms", "+ lambda_stage4 * L_stage4"], C_GLOBAL)
    )

    # Edges
    g.edge("title", "x_corrupt", style="invis", weight="5")
    g.edge("x_corrupt", "backbone", color=C_INPUT)
    g.edge("backbone", "loop", color=C_CNN, lhead="cluster_mc")
    g.edge("loop", "stack", color=C_STACK, ltail="cluster_mc")

    # Mean Branch Routing
    g.edge("stack", "mean", color=C_CNN)
    g.edge("mean", "rough", color=C_CNN)
    g.edge("rough", "l_stage4", color=C_LOSS)
    g.edge("clean", "l_stage4", color=C_INPUT)

    # Variance Branch Routing
    g.edge("stack", "var", color=C_VAR)
    g.edge("var", "inst", color=C_VAR)
    g.edge("inst", "u_map", color=C_VAR)

    # Loss Routing
    g.edge("l_stage4", "l_total", color=C_LOSS, style="dashed")

    # Alignment constraints to keep things organized
    with g.subgraph() as split:
        split.attr(rank="same")
        split.node("mean")
        split.node("var")

    with g.subgraph() as loss_row:
        loss_row.attr(rank="same")
        loss_row.node("clean")
        loss_row.node("l_stage4")

    return g


def export(out_dir: Path) -> dict[str, Path]:
    _ensure_dot_on_path()
    validate_code_truth()
    out_dir.mkdir(parents=True, exist_ok=True)
    dot = build_graph()
    base = out_dir / OUTPUT_STEM
    dot.save(str(base.with_suffix(".dot")))
    paths: dict[str, Path] = {}
    for fmt in ("svg", "png"):
        paths[fmt] = Path(dot.render(str(base), format=fmt, cleanup=False))
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate Stage 4 implementation flowchart (Graphviz, V2 Palette)"
    )
    ap.add_argument("--out-dir", default=str(_PROJECT_ROOT / "outputs" / "stage4" / "diagrams"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    archive = _PROJECT_ROOT / "outputs" / "stage4" / "scripts"
    archive.mkdir(parents=True, exist_ok=True)

    paths = export(out_dir)
    shutil.copy2(Path(__file__), archive / Path(__file__).name)

    print("Stage 4 implementation flowchart generated (V2 Standard):")
    for fmt, p in paths.items():
        print(f"  [{fmt.upper()}] {p.resolve()}")


if __name__ == "__main__":
    main()
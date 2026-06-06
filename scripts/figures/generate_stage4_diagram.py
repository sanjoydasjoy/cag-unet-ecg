"""
Stage 4 architecture diagram (MC Dropout uncertainty) via Graphviz layout.
Derived from models/stage4_uncertainty.py + runtime_graph integration.

Requires: pip install graphviz  +  Graphviz system install (dot on PATH).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import graphviz

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_STAGE4_PATH = _PROJECT_ROOT / "src" / "models" / "stage4_uncertainty.py"

OUTPUT_STEM = "stage4_architecture"
NUM_PASSES = 5

# Muted academic palette
C_BG = "#F8F7F4"
C_TEXT = "#2C3338"
C_MUTED = "#6B7280"
C_EDGE = "#E8E6E3"

C_CORRUPT = "#C85A5A"
C_CNN = "#7A76C2"
C_CNN_PANEL = "#F0EFF8"
C_CNN_DARK = "#6561A8"

C_CLEAN = "#4A6080"
C_MEAN = "#4A708B"
C_LOSS = "#6B7A8A"

C_VAR = "#528B8B"
C_STACK = "#8A9098"
C_FILM = "#5C8A6E"

_FONT = "Helvetica"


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


def _table_tensor(title: str, shape_line: str, bg: str, *, footnote: str = "") -> str:
    rows = [
        f'<TR><TD BGCOLOR="{bg}" ALIGN="CENTER">'
        f'<FONT COLOR="#FAFAF8" FACE="{_FONT}" POINT-SIZE="11"><B>{_esc(title)}</B></FONT></TD></TR>',
        f'<TR><TD BGCOLOR="{C_BG}" ALIGN="CENTER" CELLPADDING="4">'
        f'<FONT COLOR="{C_TEXT}" FACE="{_FONT}" POINT-SIZE="10">{_esc(shape_line)}</FONT></TD></TR>',
    ]
    if footnote:
        rows.append(
            f'<TR><TD BGCOLOR="{C_BG}" ALIGN="CENTER">'
            f'<FONT COLOR="{C_MUTED}" FACE="{_FONT}" POINT-SIZE="8">{_esc(footnote)}</FONT></TD></TR>'
        )
    body = "".join(rows)
    return (
        f'<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="6" '
        f'COLOR="{C_EDGE}">{body}</TABLE>>'
    )


def _table_op(title: str, subtitle: str, bg: str) -> str:
    sub_row = ""
    if subtitle:
        sub_row = (
            f'<TR><TD BGCOLOR="{bg}" ALIGN="CENTER">'
            f'<FONT COLOR="#EDECEA" FACE="{_FONT}" POINT-SIZE="9">{_esc(subtitle)}</FONT></TD></TR>'
        )
    return (
        f'<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="5" '
        f'COLOR="{C_EDGE}" BGCOLOR="{bg}">'
        f'<TR><TD ALIGN="CENTER"><FONT COLOR="#FAFAF8" FACE="{_FONT}" POINT-SIZE="11">'
        f"<B>{_esc(title)}</B></FONT></TD></TR>{sub_row}</TABLE>>"
    )


def _cnn_layer_row(title: str, subtitle: str, bg: str) -> str:
    sub = (
        f'<BR/><FONT COLOR="#EDECEA" FACE="{_FONT}" POINT-SIZE="8">'
        f"{_esc(subtitle)}</FONT>"
        if subtitle
        else ""
    )
    return (
        f'<TR><TD BGCOLOR="{bg}" ALIGN="CENTER" CELLPADDING="5" COLOR="{C_EDGE}">'
        f'<FONT COLOR="#FAFAF8" FACE="{_FONT}" POINT-SIZE="10"><B>{_esc(title)}</B></FONT>'
        f"{sub}</TD></TR>"
    )


def _table_cnn_extractor() -> str:
    """Single node: vertical CNN stack via HTML rows (required for rankdir=LR)."""
    rows = [
        f'<TR><TD BGCOLOR="{C_CNN_PANEL}" ALIGN="CENTER" CELLPADDING="6" COLOR="{C_CNN}">'
        f'<FONT COLOR="{C_CNN_DARK}" FACE="{_FONT}" POINT-SIZE="11">'
        f"<B>{_esc('Stochastic Feature Extractor')}</B></FONT></TD></TR>",
        _cnn_layer_row("Conv1D + ReLU", "Dropout (active)", C_CNN),
        _cnn_layer_row("Conv1D + ReLU", "Dropout (active)", C_CNN),
        _cnn_layer_row("Conv1D + ReLU", "Dropout (active)", C_CNN),
        _cnn_layer_row("Conv1D proj", "same T", C_CNN_DARK),
    ]
    return (
        f'<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="2" '
        f'COLOR="{C_CNN}">{"".join(rows)}</TABLE>>'
    )


def build_graph() -> graphviz.Digraph:
    g = graphviz.Digraph(
        name="stage4_mc_dropout",
        format="png",
        engine="dot",
        graph_attr={
            "rankdir": "LR",
            "splines": "ortho",
            "bgcolor": C_BG,
            "pad": "0.22",
            "nodesep": "0.16",
            "ranksep": "0.26",
            "compound": "true",
            "dpi": "600",
            "fontname": _FONT,
            "fontsize": "10",
        },
        node_attr={
            "shape": "none",
            "margin": "0",
            "fontname": _FONT,
        },
        edge_attr={
            "color": C_MUTED,
            "penwidth": "1.3",
            "arrowsize": "0.7",
            "fontname": _FONT,
        },
    )

    g.node(
        "corrupt",
        label=_table_tensor(
            "Norm Corrupt",
            "x_norm^corrupt  [T x C]",
            C_CORRUPT,
            footnote="from Stage 3 (stage3_preprocessed)",
        ),
    )

    # One node = full vertical CNN (HTML table rows)
    g.node("scout_cnn", label=_table_cnn_extractor())

    with g.subgraph(name="cluster_mc") as mc:
        mc.attr(
            label=f"MC sampling (S = {NUM_PASSES})",
            style="rounded,filled",
            fillcolor=C_CNN_PANEL,
            color=C_CNN,
            fontcolor=C_CNN_DARK,
            fontsize="10",
            fontname=_FONT,
            labeljust="l",
        )
        mc.node(
            "mc_passes",
            label=_table_op(
                f"{NUM_PASSES}x stochastic forward",
                "Dropout active at inference",
                C_CNN,
            ),
        )

    g.node(
        "stack",
        label=_table_tensor("Stack", f"[{NUM_PASSES} x B x C x T]", C_STACK),
    )

    # --- (A) Mean branch: one cluster, LR inside; parallel targets -> MSE ---
    with g.subgraph(name="cluster_mean") as mean:
        mean.attr(
            label="(A) Mean branch",
            style="rounded,filled",
            fillcolor="#EEF3F7",
            color=C_MEAN,
            fontcolor=C_MEAN,
            fontsize="10",
            fontname=_FONT,
            labeljust="l",
            rankdir="LR",
            nodesep="0.14",
            ranksep="0.2",
        )
        mean.node("mean_op", label=_table_op("mean", "over S", C_MEAN))
        mean.node("mse", label=_table_op("MSE Loss", "supervised train", C_LOSS))
        with mean.subgraph() as parallel:
            parallel.attr(rank="same")
            parallel.node(
                "rough_pred",
                label=_table_tensor("rough_pred", "x_hat_clean^rough", C_MEAN),
            )
            parallel.node(
                "norm_clean",
                label=_table_tensor("Norm Clean", "x_norm^clean (target)", C_CLEAN),
            )
        mean.edge("mean_op", "rough_pred", color=C_MEAN)
        mean.edge("rough_pred", "mse", color=C_LOSS)
        mean.edge("norm_clean", "mse", color=C_CLEAN)

    # --- (B) Variance branch: single cluster, vertical TB stack ---
    with g.subgraph(name="cluster_var") as var:
        var.attr(
            label="(B) Variance branch",
            style="rounded,filled",
            fillcolor="#EEF6F6",
            color=C_VAR,
            fontcolor=C_VAR,
            fontsize="10",
            fontname=_FONT,
            labeljust="l",
            rankdir="TB",
            nodesep="0.14",
            ranksep="0.18",
        )
        var.node("var_op", label=_table_op("Var", "over S", C_VAR))
        var.node(
            "inst_norm",
            label=_table_op("Instance norm", "u <- 1 - exp(-sigma^2)", C_VAR),
        )
        var.node(
            "uncertainty",
            label=_table_tensor("uncertainty", "u  [T x C]", C_VAR),
        )
        var.node(
            "film",
            label=_table_tensor(
                "Stage 5 FiLM",
                "gamma, beta per lead",
                C_FILM,
                footnote="generate_film_parameters()",
            ),
        )
        var.edge("var_op", "inst_norm", color=C_VAR)
        var.edge("inst_norm", "uncertainty", color=C_VAR)
        var.edge("uncertainty", "film", color=C_FILM)

    g.edge("corrupt", "scout_cnn", color=C_CORRUPT)
    g.edge("scout_cnn", "mc_passes", color=C_CNN, lhead="cluster_mc")
    g.edge("mc_passes", "stack", color=C_CNN, ltail="cluster_mc")
    g.edge("stack", "mean_op", color=C_MEAN, lhead="cluster_mean")
    g.edge("stack", "var_op", color=C_VAR, lhead="cluster_var")

    return g


def validate_code_truth() -> None:
    text = _STAGE4_PATH.read_text(encoding="utf-8")
    for needle in (
        "Stage4ScoutCNN",
        "torch.stack(preds",
        "torch.var(stacked",
        "torch.mean(stacked",
        "nn.Dropout",
        "1.0 - torch.exp",
        "Stage4MCOutputs",
    ):
        if needle not in text:
            raise AssertionError(f"Diagram/code mismatch: missing {needle!r} in stage4_uncertainty.py")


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
    ap = argparse.ArgumentParser(description="Generate Stage 4 architecture diagram (Graphviz)")
    ap.add_argument("--out-dir", default=str(_PROJECT_ROOT / "outputs" / "stage4" / "diagrams"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    archive = _PROJECT_ROOT / "outputs" / "stage4" / "scripts"
    archive.mkdir(parents=True, exist_ok=True)

    try:
        paths = export(out_dir)
    except graphviz.ExecutableNotFound as exc:
        print(str(exc), file=sys.stderr)
        print("Install Graphviz: winget install Graphviz.Graphviz", file=sys.stderr)
        sys.exit(1)

    shutil.copy2(Path(__file__), archive / Path(__file__).name)
    print("Stage 4 architecture diagram generated (Graphviz layout):")
    for fmt, p in paths.items():
        print(f"  [{fmt.upper()}] {p.resolve()}")


if __name__ == "__main__":
    main()

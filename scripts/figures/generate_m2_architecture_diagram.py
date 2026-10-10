"""
Generate a clean high-level architecture diagram for the M2 model.

This is a flat, publication-style schematic intended for IEEE thesis use.
It abstracts away PyTorch internals and shows only the high-level data flow:
- corrupted 12-lead ECG
- preprocessing
- encoder
- latent representation
- FiLM conditioning branch
- decoder
- reconstruction output
- training losses (separate panel)

Exports SVG and PDF with editable text.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_OUT_DIR = _PROJECT_ROOT / "outputs" / "paper_figures" / "m2_architecture"

C_BG = "#FBFCFE"
C_TEXT = "#111827"
C_MUTED = "#526072"
C_FRAME = "#D5DDE6"
C_ARROW = "#4B5563"
C_LOSS = "#B45309"

C_INPUT = "#2F80ED"
C_PRE = "#0F766E"
C_ENC = "#2563EB"
C_LAT = "#7C3AED"
C_FILM = "#0F8B8D"
C_DEC = "#C26A00"
C_OUT = "#5B57D5"


def _panel(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    title: str,
    lines: list[str],
    accent: str,
    fill: str = "white",
    title_size: float = 11.0,
    body_size: float = 8.6,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fill,
        edgecolor=C_FRAME,
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(box)
    box.set_path_effects([
        pe.withSimplePatchShadow(offset=(1.0, -1.0), shadow_rgbFace=(0.84, 0.88, 0.92), alpha=0.14),
        pe.Normal(),
    ])
    ax.add_patch(Rectangle((x, y + h - 0.16), w, 0.16, facecolor=accent, edgecolor=accent, linewidth=0, zorder=4))
    ax.text(x + 0.18, y + h - 0.34, title, ha="left", va="top", fontsize=title_size, fontweight="bold", color=C_TEXT, zorder=5)
    ty = y + h - 0.72
    for i, line in enumerate(lines):
        ax.text(x + 0.2, ty - i * 0.24, line, ha="left", va="top", fontsize=body_size, color=C_TEXT, zorder=5)


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], *, color: str = C_ARROW, rad: float = 0.0, lw: float = 2.0) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            zorder=10,
        )
    )


def build_figure() -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig = plt.figure(figsize=(16.5, 9), dpi=100)
    fig.patch.set_facecolor(C_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(8.25, 8.55, "M2 Architecture: Failure-Aware ECG Reconstruction", ha="center", va="center", fontsize=17.5, fontweight="bold", color=C_TEXT)
    ax.text(8.25, 8.2, "High-level module flow from corrupted 12-lead ECG to reconstructed output", ha="center", va="center", fontsize=9.6, color=C_MUTED)

    # Main pipeline.
    y = 5.85
    w = 2.05
    h = 1.18
    xs = [0.85, 3.25, 5.65, 8.05, 10.45, 12.85]
    main = [
        ("Input", C_INPUT, ["Corrupted 12-lead ECG", "Stage-2 failure / noise"], "input"),
        ("Preprocessing", C_PRE, ["Light stabilization", "Stage-3 anchoring"], "preprocess"),
        ("Encoder", C_ENC, ["CNN-Transformer hybrid", "Failure-aware features"], "encoder"),
        ("Latent", C_LAT, ["Latent representation", "Physiology-preserving embedding"], "latent"),
        ("Decoder", C_FILM, ["FiLM-conditioned decoder", "Lead-adaptive reconstruction"], "decoder"),
        ("Output", C_OUT, ["Reconstructed 12-lead ECG", "Clinically interpretable waveform"], "output"),
    ]

    for x, (title, accent, lines, tag) in zip(xs, main):
        _panel(ax, x, y, w, h, title=title, lines=lines, accent=accent, title_size=11.2, body_size=8.5)
        ax.text(x + w / 2, y + h + 0.34, tag.upper(), ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=accent)

    for i in range(len(xs) - 1):
        _arrow(ax, (xs[i] + w, y + h / 2), (xs[i + 1] - 0.08, y + h / 2), lw=2.2)

    # Conditioning branch.
    yb = 3.0
    bw = 2.15
    bh = 1.02
    _panel(ax, 4.05, yb, bw, bh, title="Uncertainty estimator", lines=["MC-dropout scout", "Lead-wise uncertainty maps"], accent=C_LAT, title_size=10.8, body_size=8.4)
    _panel(ax, 7.05, yb, bw, bh, title="FiLM conditioning", lines=["Gamma / beta", "Lead-adaptive modulation"], accent=C_FILM, title_size=10.8, body_size=8.4)

    _arrow(ax, (5.2, yb + bh / 2), (7.0, yb + bh / 2), lw=2.2)
    _arrow(ax, (5.1, yb + bh), (6.95, y - 0.02), color=C_LAT, rad=0.18, lw=1.9)
    _arrow(ax, (8.1, yb + bh), (9.15, y - 0.02), color=C_FILM, rad=0.12, lw=1.9)

    # Loss panel.
    loss_y = 1.0
    loss = FancyBboxPatch(
        (0.85, loss_y),
        14.85,
        1.45,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#FFFDF9",
        edgecolor="#E3D6C2",
        linewidth=1.0,
        zorder=2,
    )
    ax.add_patch(loss)
    ax.add_patch(Rectangle((0.85, loss_y + 1.29), 14.85, 0.16, facecolor=C_LOSS, edgecolor=C_LOSS, linewidth=0, zorder=3))
    ax.text(1.08, loss_y + 1.08, "Training losses (separate branch)", ha="left", va="center", fontsize=10.8, fontweight="bold", color=C_TEXT)
    ax.text(1.08, loss_y + 0.69, "Reconstruction + morphology + physiology + representation", ha="left", va="center", fontsize=9.0, color=C_TEXT)
    ax.text(1.08, loss_y + 0.38, "Auxiliary Stage-4 scout loss for uncertainty learning", ha="left", va="center", fontsize=9.0, color=C_TEXT)

    _arrow(ax, (14.9, y + 0.02), (14.9, loss_y + 1.44), color=C_LOSS, rad=0.0, lw=2.0)
    _arrow(ax, (8.15, yb + bh), (8.15, loss_y + 1.44), color=C_LOSS, rad=0.0, lw=2.0)

    ax.text(0.9, 0.28, "Editable text export: SVG + PDF", ha="left", va="center", fontsize=8.4, color=C_MUTED)

    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the M2 architecture diagram")
    ap.add_argument("--out-dir", default=str(_DEFAULT_OUT_DIR))
    ap.add_argument("--stem", default="m2_architecture")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = build_figure()
    base = out_dir / args.stem
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(base.with_suffix(".png"), dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote_svg={base.with_suffix('.svg')}")
    print(f"wrote_pdf={base.with_suffix('.pdf')}")
    print(f"wrote_png={base.with_suffix('.png')}")


if __name__ == "__main__":
    main()
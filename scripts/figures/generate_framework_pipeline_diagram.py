"""
Generate a linear, publication-style 3D block diagram for the thesis pipeline.

The figure is intentionally restrained and modeled after the reference style:
- single left-to-right chain of pseudo-3D blocks
- short labels above blocks and concise captions below
- minimal color palette with strong readability
- SVG and 600 DPI PNG export

Default output:
  ecg_thesis/outputs/paper_figures/framework_pipeline_q1/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_OUT_DIR = _PROJECT_ROOT / "outputs" / "paper_figures" / "framework_pipeline_q1"

C_BG = "#FBFCFE"
C_TEXT = "#111827"
C_MUTED = "#4B5563"
C_ARC = "#52525B"
C_LEGEND = "#64748B"

C_INPUT = "#2F80ED"
C_CORRUPT = "#0F766E"
C_PREPROC = "#2563EB"
C_UNCERT = "#7C3AED"
C_ENCODER = "#0F8B8D"
C_RECON = "#C26A00"
C_OUTPUT = "#5B57D5"
C_PHASE6 = "#B91C1C"


def _rgb(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    r, g, b = to_rgb(hex_color)
    return (r, g, b, alpha)


def _shade(hex_color: str, factor: float) -> str:
    r, g, b = to_rgb(hex_color)
    r = min(max(r * factor, 0.0), 1.0)
    g = min(max(g * factor, 0.0), 1.0)
    b = min(max(b * factor, 0.0), 1.0)
    return (r, g, b)


def _draw_block(
    ax: plt.Axes,
    cx: float,
    cy: float,
    *,
    face: str,
    label: str,
    top_label: str,
    bottom_label: str,
    w: float = 1.25,
    h: float = 0.98,
    d: float = 0.42,
) -> None:
    """Pseudo-3D feature block, styled after the attached reference figure."""
    dx, dy = d * 0.86, d * 0.55
    front = Polygon(
        [
            (cx - w / 2, cy - h / 2),
            (cx + w / 2, cy - h / 2),
            (cx + w / 2, cy + h / 2),
            (cx - w / 2, cy + h / 2),
        ],
        closed=True,
        facecolor=_shade(face, 1.08),
        edgecolor=face,
        linewidth=1.4,
        zorder=4,
    )
    top = Polygon(
        [
            (cx - w / 2, cy + h / 2),
            (cx - w / 2 + dx, cy + h / 2 + dy),
            (cx + w / 2 + dx, cy + h / 2 + dy),
            (cx + w / 2, cy + h / 2),
        ],
        closed=True,
        facecolor=_shade(face, 1.22),
        edgecolor=face,
        linewidth=1.1,
        zorder=5,
    )
    side = Polygon(
        [
            (cx + w / 2, cy - h / 2),
            (cx + w / 2 + dx, cy - h / 2 + dy),
            (cx + w / 2 + dx, cy + h / 2 + dy),
            (cx + w / 2, cy + h / 2),
        ],
        closed=True,
        facecolor=_shade(face, 0.82),
        edgecolor=face,
        linewidth=1.1,
        zorder=3,
    )
    for patch in (side, front, top):
        ax.add_patch(patch)
    front.set_path_effects([pe.withSimplePatchShadow(offset=(1.2, -1.2), shadow_rgbFace=(0.75, 0.8, 0.88), alpha=0.16)])

    ax.text(cx, cy + 0.02, label, ha="center", va="center", fontsize=12.0, fontweight="bold", color="white", zorder=8)
    if top_label:
        ax.text(cx, cy + h / 2 + dy + 0.52, top_label, ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=face, zorder=9)
    ax.text(cx, cy - h / 2 - 0.43, bottom_label, ha="center", va="top", fontsize=10.6, color=C_TEXT, zorder=9)


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], *, color: str = C_ARC) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=2.3,
            color=color,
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
        }
    )

    fig = plt.figure(figsize=(16, 10), dpi=100)
    fig.patch.set_facecolor(C_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(8.0, 9.45, "Proposed Physiological Reconstruction Framework", ha="center", va="center", fontsize=18, fontweight="bold", color=C_TEXT)
    ax.text(8.0, 9.08, "Failure-aware ECG recovery under realistic corruption and adaptive reconstruction", ha="center", va="center", fontsize=9.6, color=C_MUTED)

    # Row 1: acquisition to preprocessing.
    y = 6.95
    centers = [2.0, 5.1, 8.2]
    blocks = [
        ("Input", "", "Raw ECG\nPTB-XL / MIT-BIH / LUDB", C_INPUT, 1.55),
        ("Corruption", "", "Biophysical corruption\nMotion, EMG, lead failure", C_CORRUPT, 1.48),
        ("Preprocess", "", "Weak stabilization\nMorphology-safe normalization", C_PREPROC, 1.42),
    ]

    widths = [1.45, 1.42, 1.38]
    heights = [1.08, 1.02, 1.0]

    for i, ((label, top, bottom, color, depth), cx, w, h) in enumerate(zip(blocks, centers, widths, heights)):
        _draw_block(ax, cx, y, face=color, label=label, top_label=top, bottom_label=bottom, w=w, h=h, d=depth)
        if i < len(centers) - 1:
            right_edge = cx + w / 2 + depth * 0.86 + 0.06
            next_left = centers[i + 1] - widths[i + 1] / 2 - 0.14
            _arrow(ax, (right_edge, y + 0.08), (next_left, y + 0.08))

    ax.text(0.95, 8.12, "Stage 1–3  |  Acquisition and corruption", ha="left", va="center", fontsize=10.7, color=C_MUTED, fontweight="bold")

    # Row 2: uncertainty and encoder.
    y2 = 3.85
    centers2 = [4.0, 7.8]
    blocks2 = [
        ("Uncertainty", "", "Lead-wise corruption field\nMC Dropout / Bayesian", C_UNCERT, 1.40),
        ("Encoder", "", "Failure-aware encoder\nFiLM modulation", C_ENCODER, 1.44),
    ]
    widths2 = [1.50, 1.48]
    heights2 = [1.02, 1.02]
    for i, ((label, top, bottom, color, depth), cx, w, h) in enumerate(zip(blocks2, centers2, widths2, heights2)):
        _draw_block(ax, cx, y2, face=color, label=label, top_label=top, bottom_label=bottom, w=w, h=h, d=depth)
        if i == 0:
            right_edge = cx + w / 2 + depth * 0.86 + 0.06
            next_left = centers2[1] - widths2[1] / 2 - 0.14
            _arrow(ax, (right_edge, y2 + 0.08), (next_left, y2 + 0.08))

    ax.text(0.95, 5.18, "Stage 4–5  |  Adaptive recovery", ha="left", va="center", fontsize=10.7, color=C_MUTED, fontweight="bold")

    # Row 3: reconstruction and output.
    y3 = 1.05
    centers3 = [4.0, 7.8, 11.8]
    blocks3 = [
        ("Reconstruction", "", "Multi-task recovery\nMorphology + physiology", C_RECON, 1.52),
        ("Output", "", "Reconstructed ECG\nClinically interpretable", C_OUTPUT, 1.14),
        ("Eval", "", "Signal, morphology\nClinical stress testing", C_PHASE6, 1.26),
    ]
    widths3 = [1.56, 0.92, 1.30]
    heights3 = [1.02, 0.84, 0.98]
    for i, ((label, top, bottom, color, depth), cx, w, h) in enumerate(zip(blocks3, centers3, widths3, heights3)):
        _draw_block(ax, cx, y3, face=color, label=label, top_label=top, bottom_label=bottom, w=w, h=h, d=depth)
        if i < len(centers3) - 1:
            right_edge = cx + w / 2 + depth * 0.86 + 0.06
            next_left = centers3[i + 1] - widths3[i + 1] / 2 - 0.14
            _arrow(ax, (right_edge, y3 + 0.08), (next_left, y3 + 0.08))

    ax.text(0.95, 2.35, "Stage 6–9  |  Reconstruction and evaluation", ha="left", va="center", fontsize=10.7, color=C_MUTED, fontweight="bold")
    _arrow(ax, (12.45, y3 + 0.08), (13.55, y3 + 0.08), color=C_ARC)
    ax.text(13.78, 1.18, "Multi-domain use", ha="left", va="top", fontsize=9.0, color=C_MUTED)

    ax.text(0.95, 0.23, "Depth = channel complexity; size = spatial / temporal resolution", ha="left", va="center", fontsize=8.8, color=C_LEGEND)

    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the thesis framework pipeline diagram")
    ap.add_argument("--out-dir", default=str(_DEFAULT_OUT_DIR))
    ap.add_argument("--stem", default="framework_pipeline_q1")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = build_figure()
    base = out_dir / args.stem
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote_png={base.with_suffix('.png')}")
    print(f"wrote_svg={base.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
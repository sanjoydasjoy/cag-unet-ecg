"""
Q1-style tensor data-flow diagram for Stage 3 (anchored_normalize.py).
Vibrant, colorblind-safe palette; visual flow only (minimal prose).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.colors import to_rgb

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ANCHORED_PATH = _PROJECT_ROOT / "src" / "thesis_pipeline" / "preprocess" / "anchored_normalize.py"

OUTPUT_STEM = "stage3_anchored_normalization_q1"
_IQR_EPS = 1e-8
_TIME_AXIS = 0

# Colorblind-safe vibrant academic palette
C_CLEAN = "#1B4F8A"       # deep sapphire
C_CLEAN_LIGHT = "#4A86C5"
C_CORRUPT = "#D64B3C"      # coral crimson
C_CORRUPT_LIGHT = "#F08A7E"
C_STATS = "#0D9488"         # teal
C_STATS_LIGHT = "#5EEAD4"
C_OP = "#7C3AED"            # violet ops
C_OP_GLOW = "#C4B5FD"
C_NORM_CLEAN = "#2563EB"
C_NORM_CORRUPT = "#DC2626"
C_BG = "#FAFBFE"
C_TEXT = "#0F172A"
C_MUTED = "#64748B"
C_BLOCK = "#94A3B8"         # "no connection" strike


def _hex_rgb(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    r, g, b = to_rgb(hex_color)
    return (r, g, b, alpha)


def _draw_iso_tensor(
    ax: plt.Axes,
    cx: float,
    cy: float,
    *,
    face: str,
    face_top: str,
    face_side: str,
    label: str,
    shape_label: str,
    w: float = 1.35,
    h: float = 0.95,
    d: float = 0.42,
) -> None:
    """Pseudo-3D tensor block (T × C plate)."""
    dx, dy = d * 0.86, d * 0.5
    front = Polygon(
        [
            (cx - w / 2, cy - h / 2),
            (cx + w / 2, cy - h / 2),
            (cx + w / 2, cy + h / 2),
            (cx - w / 2, cy + h / 2),
        ],
        closed=True,
        facecolor=face,
        edgecolor="white",
        linewidth=2.0,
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
        facecolor=face_top,
        edgecolor="white",
        linewidth=1.6,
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
        facecolor=face_side,
        edgecolor="white",
        linewidth=1.6,
        zorder=3,
    )
    for patch in (side, front, top):
        ax.add_patch(patch)

    ax.text(cx, cy + 0.05, label, ha="center", va="center", fontsize=10.5, fontweight="bold", color="white", zorder=8)
    ax.text(
        cx,
        cy - h / 2 - 0.28,
        shape_label,
        ha="center",
        va="top",
        fontsize=9.5,
        color=C_TEXT,
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=face, alpha=0.92, linewidth=1.2),
    )


def _op_node(ax: plt.Axes, cx: float, cy: float, text: str, sub: str = "") -> None:
    box = FancyBboxPatch(
        (cx - 1.05, cy - 0.42),
        2.1,
        0.84,
        boxstyle="round,rounding_size=0.12,pad=0.02",
        facecolor=C_OP,
        edgecolor="white",
        linewidth=2.2,
        zorder=6,
    )
    ax.add_patch(box)
    box.set_path_effects(
        [
            pe.withSimplePatchShadow(offset=(2, -2), shadow_rgbFace=C_OP_GLOW, alpha=0.55, rho=0.2),
            pe.Normal(),
        ]
    )
    ax.text(cx, cy + 0.08, text, ha="center", va="center", fontsize=9.8, fontweight="bold", color="white", zorder=9)
    if sub:
        ax.text(cx, cy - 0.18, sub, ha="center", va="center", fontsize=7.8, color="#EDE9FE", zorder=9)


def _stat_chip(ax: plt.Axes, cx: float, cy: float, title: str, formula: str) -> None:
    chip = FancyBboxPatch(
        (cx - 1.35, cy - 0.38),
        2.7,
        0.76,
        boxstyle="round,rounding_size=0.1,pad=0.02",
        facecolor=C_STATS,
        edgecolor="white",
        linewidth=1.8,
        zorder=6,
    )
    ax.add_patch(chip)
    chip.set_path_effects([pe.withSimplePatchShadow(offset=(1.5, -1.5), shadow_rgbFace=C_STATS_LIGHT, alpha=0.45)])
    ax.text(cx, cy + 0.1, title, ha="center", va="center", fontsize=9, fontweight="bold", color="white", zorder=9)
    ax.text(cx, cy - 0.14, formula, ha="center", va="center", fontsize=8.2, color="#CCFBF1", zorder=9)


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str,
    *,
    style: str = "-|>",
    lw: float = 2.2,
    linestyle: str = "solid",
    connectionstyle: str = "arc3,rad=0.0",
    zorder: int = 2,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        color=color,
        linewidth=lw,
        linestyle=linestyle,
        mutation_scale=14,
        connectionstyle=connectionstyle,
        zorder=zorder,
    )
    ax.add_patch(arr)


def build_figure() -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "cm",
        }
    )

    fig, ax = plt.subplots(figsize=(14, 8.5), dpi=100)
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.5)
    ax.axis("off")

    # Title
    ax.text(
        7,
        8.15,
        "Stage 3 — Anchored Per-Sample Normalization",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color=C_TEXT,
    )
    ax.text(
        7,
        7.72,
        "apply_stage3_anchored  •  layout (T, C)  •  stats axis = 0  •  ε = 1e-8",
        ha="center",
        va="center",
        fontsize=9.5,
        color=C_MUTED,
        fontfamily="monospace",
    )

    # --- Input tensors (top row) ---
    y_in = 6.35
    x_clean, x_corrupt = 3.2, 10.8
    _draw_iso_tensor(
        ax,
        x_clean,
        y_in,
        face=C_CLEAN,
        face_top=C_CLEAN_LIGHT,
        face_side="#163F6B",
        label="RAW Clean",
        shape_label=r"$x_{\mathrm{clean}} \in \mathbb{R}^{T \times C}$",
    )
    _draw_iso_tensor(
        ax,
        x_corrupt,
        y_in,
        face=C_CORRUPT,
        face_top=C_CORRUPT_LIGHT,
        face_side="#A83228",
        label="RAW Corrupt",
        shape_label=r"$x_{\mathrm{corrupt}} \in \mathbb{R}^{T \times C}$",
    )

    # Clean-only stats branch (center)
    y_stats = 4.55
    x_stats = 5.2
    stats_panel = FancyBboxPatch(
        (x_stats - 2.0, y_stats - 1.05),
        4.0,
        2.1,
        boxstyle="round,rounding_size=0.15,pad=0.02",
        facecolor="#ECFDF5",
        edgecolor=C_STATS,
        linewidth=2.0,
        linestyle="-",
        zorder=1,
    )
    ax.add_patch(stats_panel)
    ax.text(
        x_stats,
        y_stats + 0.82,
        "Anchor statistics (CLEAN only)",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=C_STATS,
    )

    _stat_chip(
        ax,
        x_stats,
        y_stats + 0.25,
        "median_clean",
        r"$\mathrm{median}(x_{\mathrm{clean}},\ \mathrm{axis}{=}0)$",
    )
    _stat_chip(
        ax,
        x_stats,
        y_stats - 0.55,
        "scale",
        rf"$Q_{{0.75}} - Q_{{0.25}} + \varepsilon,\ \varepsilon={_IQR_EPS}$",
    )

    # Clean → stats (solid teal)
    _arrow(ax, (x_clean, y_in - 0.65), (x_stats - 0.5, y_stats + 1.0), C_STATS, connectionstyle="arc3,rad=0.15", lw=2.8)

    # Corrupt ⊘ stats (blocked)
    mid_x = (x_corrupt + x_stats) / 2 + 0.3
    ax.plot([x_corrupt - 0.3, mid_x], [y_in - 0.5, y_stats + 0.9], color=C_BLOCK, linewidth=2.0, linestyle=(0, (6, 5)), zorder=2)
    ax.add_patch(Circle((mid_x, y_stats + 0.95), 0.22, facecolor="white", edgecolor=C_CORRUPT, linewidth=2.5, zorder=7))
    ax.text(mid_x, y_stats + 0.95, "X", ha="center", va="center", fontsize=11, fontweight="bold", color=C_CORRUPT, zorder=8)
    ax.text(
        mid_x + 0.15,
        y_stats + 1.35,
        "no stats from corrupt",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=C_CORRUPT,
        fontstyle="italic",
    )

    # --- Affine transform nodes ---
    y_affine = 2.55
    x_aff_c, x_aff_r = 3.5, 10.5
    _op_node(ax, x_aff_c, y_affine, "Affine Transform", r"$(x - \mathrm{median}) / \mathrm{scale}$")
    _op_node(ax, x_aff_r, y_affine, "Affine Transform", r"same anchors")

    # Stats → both affines
    _arrow(ax, (x_stats - 0.8, y_stats - 1.0), (x_aff_c, y_affine + 0.5), C_STATS, connectionstyle="arc3,rad=-0.12", lw=2.4)
    _arrow(ax, (x_stats + 0.8, y_stats - 1.0), (x_aff_r, y_affine + 0.5), C_STATS, connectionstyle="arc3,rad=0.12", lw=2.4)

    # Inputs → affines
    _arrow(ax, (x_clean, y_in - 0.7), (x_aff_c, y_affine + 0.45), C_CLEAN, connectionstyle="arc3,rad=0.22", lw=2.2)
    _arrow(ax, (x_corrupt, y_in - 0.7), (x_aff_r, y_affine + 0.45), C_CORRUPT, connectionstyle="arc3,rad=-0.22", lw=2.2)

    # --- Output tensors ---
    y_out = 0.95
    _draw_iso_tensor(
        ax,
        x_aff_c,
        y_out,
        face=C_NORM_CLEAN,
        face_top="#60A5FA",
        face_side="#1D4ED8",
        label="Norm Clean",
        shape_label=r"$x^{\mathrm{norm}}_{\mathrm{clean}}$",
        w=1.25,
        h=0.82,
        d=0.36,
    )
    _draw_iso_tensor(
        ax,
        x_aff_r,
        y_out,
        face=C_NORM_CORRUPT,
        face_top="#F87171",
        face_side="#B91C1C",
        label="Norm Corrupt",
        shape_label=r"$x^{\mathrm{norm}}_{\mathrm{corrupt}}$  → Stage 4",
        w=1.25,
        h=0.82,
        d=0.36,
    )

    _arrow(ax, (x_aff_c, y_affine - 0.45), (x_aff_c, y_out + 0.55), C_NORM_CLEAN, lw=2.6)
    _arrow(ax, (x_aff_r, y_affine - 0.45), (x_aff_r, y_out + 0.55), C_NORM_CORRUPT, lw=2.6)

    # Legend strip
    legend_y = 0.22
    for lx, col, name in [
        (2.0, C_CLEAN, "Clean stream"),
        (5.3, C_CORRUPT, "Corrupt stream"),
        (8.6, C_STATS, "Anchors (clean)"),
        (11.9, C_OP, "Affine op"),
    ]:
        ax.add_patch(FancyBboxPatch((lx - 0.55, legend_y - 0.12), 0.35, 0.24, boxstyle="square,pad=0", facecolor=col, edgecolor="none"))
        ax.text(lx, legend_y, name, ha="left", va="center", fontsize=8, color=C_MUTED)

    return fig


def validate_against_code() -> None:
    text = _ANCHORED_PATH.read_text(encoding="utf-8")
    assert "_TIME_AXIS = 0" in text and "_IQR_EPS = 1e-8" in text
    assert "compute_anchored_normalization_stats" in text
    assert "clean_norm" in text and "corrupted_norm" in text


def export(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    validate_against_code()
    fig = build_figure()
    paths = {}
    for ext, dpi in (("png", 600), ("svg", None)):
        path = out_dir / f"{OUTPUT_STEM}.{ext}"
        kw = dict(bbox_inches="tight", pad_inches=0.15, facecolor=C_BG, edgecolor="none")
        if dpi:
            kw["dpi"] = dpi
        fig.savefig(path, **kw)
        paths[ext] = path
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Q1 tensor data-flow diagram for Stage 3")
    ap.add_argument("--out-dir", default=str(_PROJECT_ROOT / "outputs" / "stage3" / "diagrams"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    archive = _PROJECT_ROOT / "outputs" / "stage3" / "scripts"
    archive.mkdir(parents=True, exist_ok=True)

    paths = export(out_dir)
    shutil.copy2(Path(__file__), archive / Path(__file__).name)

    print("Generated:")
    for ext, p in paths.items():
        print(f"  {ext}: {p.resolve()}")


if __name__ == "__main__":
    main()

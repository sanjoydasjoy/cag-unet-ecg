from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

STAGE3_MODULE = "thesis_pipeline.preprocess.anchored_normalize"
STAGE3_ENTRY = "apply_stage3_anchored"
RUNTIME_CALLER = "thesis_pipeline.pipeline.runtime_graph._run_stage2_stage3_numpy"
_ANCHORED_NORMALIZE_PATH = _SRC_DIR / "thesis_pipeline" / "preprocess" / "anchored_normalize.py"

_IQR_EPS = 1e-8
_TIME_AXIS = 0
OUTPUT_STEM = "stage3_anchored_normalization"

# Canvas in inches (fixed layout grid)
_W = 10.0
_H = 13.5


def _hline(ax: plt.Axes, y: float, x0: float = 0.45, x1: float = 9.55, **kwargs) -> None:
    ax.plot([x0, x1], [y, y], color=kwargs.get("color", "0.25"), linewidth=kwargs.get("lw", 1.0), zorder=1)


def _strike_text(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    ha: str = "center",
    fontsize: float = 9.0,
    color: str = "0.35",
) -> None:
    ax.text(x, y, text, ha=ha, va="center", fontsize=fontsize, color=color, zorder=3)
    char_w = 0.055 * fontsize / 9.0
    if ha == "center":
        half = len(text) * char_w * 0.5
        x0, x1 = x - half, x + half
    elif ha == "right":
        x0, x1 = x - len(text) * char_w, x
    else:
        x0, x1 = x, x + len(text) * char_w
    ax.plot([x0, x1], [y, y], color="0.55", linewidth=1.4, zorder=4, solid_capstyle="round")


def _panel(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    face: str = "white",
    edge: str = "0.2",
    lw: float = 1.0,
) -> None:
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
            zorder=1,
        )
    )


def _centered_block(ax: plt.Axes, y: float, lines: list[str], *, fontsize: float = 9.5, spacing: float = 0.38) -> float:
    """Draw centered lines; return y below last line."""
    for i, line in enumerate(lines):
        weight = "bold" if i == 0 and line.endswith(":") else "normal"
        ax.text(
            _W / 2,
            y - i * spacing,
            line,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=weight,
            color="0.05",
            zorder=5,
        )
    return y - (len(lines) - 1) * spacing - spacing * 0.6


def build_figure() -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
        }
    )

    fig, ax = plt.subplots(figsize=(_W, _H))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, _W)
    ax.set_ylim(0, _H)
    ax.axis("off")

    y = _H - 0.55

    # --- Title block ---
    ax.text(
        _W / 2,
        y,
        "Stage 3 — Anchored Per-Sample Normalization (Active Implementation)",
        ha="center",
        va="top",
        fontsize=15,
        fontweight="bold",
        color="0.02",
    )
    y -= 0.55
    ax.text(
        _W / 2,
        y,
        f"Code: {STAGE3_MODULE}.{STAGE3_ENTRY}()  |  Runtime: {RUNTIME_CALLER}()",
        ha="center",
        va="top",
        fontsize=8.2,
        color="0.35",
    )
    y -= 0.42
    ax.text(
        _W / 2,
        y,
        f"Layout $(T, C)$ — statistics over time axis (dim = {_TIME_AXIS}), per lead",
        ha="center",
        va="top",
        fontsize=9,
        color="0.35",
    )
    y -= 0.38
    ax.text(_W - 0.45, y, "RAW amplitude space", ha="right", va="top", fontsize=9.5, fontstyle="italic", color="0.3")
    y -= 0.22
    _hline(ax, y)

    # --- RAW inputs (two columns) ---
    y -= 0.35
    col_w, col_h = 4.15, 1.35
    left_x = 0.55
    right_x = _W - 0.55 - col_w
    col_y = y - col_h

    _panel(ax, left_x, col_y, col_w, col_h, face="0.97", edge="0.35")
    _panel(ax, right_x, col_y, col_w, col_h, face="0.97", edge="0.35")

    ax.text(
        left_x + col_w / 2,
        col_y + col_h * 0.62,
        "RAW clean ECG",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
    )
    ax.text(
        left_x + col_w / 2,
        col_y + col_h * 0.28,
        r"$x_{\mathrm{clean}} \in \mathbb{R}^{T \times C}$",
        ha="center",
        va="center",
        fontsize=10,
    )
    ax.text(
        right_x + col_w / 2,
        col_y + col_h * 0.62,
        "RAW corrupted ECG (Stage 2 out.)",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
    )
    ax.text(
        right_x + col_w / 2,
        col_y + col_h * 0.28,
        r"$x_{\mathrm{corrupt}} \in \mathbb{R}^{T \times C}$",
        ha="center",
        va="center",
        fontsize=10,
    )

    # Arrow: clean column only → stats
    ax.annotate(
        "",
        xy=(_W / 2, col_y - 0.15),
        xytext=(left_x + col_w / 2, col_y),
        arrowprops=dict(arrowstyle="-|>", color="0.25", lw=1.3, connectionstyle="arc3,rad=0.12"),
        zorder=2,
    )

    y = col_y - 0.55
    _strike_text(
        ax,
        _W / 2,
        y,
        "Corrupted signal is NOT used to compute normalization statistics",
        fontsize=9,
    )
    _hline(ax, y - 0.18, lw=0.8)

    y -= 0.55
    ax.text(_W / 2, y, "CLEAN only", ha="center", va="center", fontsize=10, fontweight="bold", color="0.15")

    y -= 0.45
    y = _centered_block(
        ax,
        y,
        [
            r"Compute anchors from $x_{\mathrm{clean}}$ only:",
            r"$\mathrm{median}_{\mathrm{clean}} = \mathrm{median}(x_{\mathrm{clean}},\ \mathrm{axis}=0)$",
            rf"$\mathrm{{scale}} = Q_{{0.75}}(x_{{\mathrm{{clean}}}}) - Q_{{0.25}}(x_{{\mathrm{{clean}}}}) + \varepsilon,\ \varepsilon = {_IQR_EPS}$",
        ],
        fontsize=9.8,
        spacing=0.42,
    )

    _hline(ax, y)
    y -= 0.35

    # Properties box (right)
    prop_w, prop_h = 3.55, 2.55
    prop_x = _W - 0.5 - prop_w
    prop_y = y - prop_h - 0.15
    _panel(ax, prop_x, prop_y, prop_w, prop_h, face="0.98", edge="0.4")
    ax.text(
        prop_x + prop_w / 2,
        prop_y + prop_h - 0.35,
        "Properties (active Stage 3 only):",
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
    )
    bullets = [
        "Per-sample anchors;",
        "no dataset-level normalization",
        "Statistics from clean ECG only",
        "Identical affine map for clean and corrupted",
        "Invertible affine transform;",
        "morphology unchanged",
    ]
    by = prop_y + prop_h - 0.75
    for b in bullets:
        ax.text(prop_x + 0.2, by, f"• {b}", ha="left", va="top", fontsize=8.2, color="0.12")
        by -= 0.34

    # Shared anchors (struck through) + affine block (left/center column)
    y_mid = y - 0.1
    _strike_text(
        ax,
        _W / 2,
        y_mid,
        "Shared anchors (per lead):  median_clean ,  scale",
        ha="center",
        fontsize=9.5,
    )

    y_mid -= 0.55
    ax.text(
        _W / 2,
        y_mid,
        "Affine forward (morphology-preserving):",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
    )

    y_mid -= 0.42
    y_mid = _centered_block(
        ax,
        y_mid,
        [
            r"$x^{\mathrm{norm}}_{\mathrm{clean}} = (x_{\mathrm{clean}} - \mathrm{median}_{\mathrm{clean}}) / \mathrm{scale}$",
            r"$x^{\mathrm{norm}}_{\mathrm{corrupt}} = (x_{\mathrm{corrupt}} - \mathrm{median}_{\mathrm{clean}}) / \mathrm{scale}$",
            r"(same anchors; no filtering, no denoising, no learned transform)",
        ],
        fontsize=9.5,
        spacing=0.4,
    )

    # Normalized region
    y_norm_label = prop_y - 0.35
    ax.text(
        _W - 0.45,
        y_norm_label,
        "Normalized space (Stage 4+ input branch)",
        ha="right",
        va="top",
        fontsize=9.5,
        fontstyle="italic",
        color="0.3",
    )

    out_h = 1.05
    out_y = y_norm_label - out_h - 0.25
    out_w = 8.2
    out_x = (_W - out_w) / 2
    _panel(ax, out_x, out_y, out_w, out_h, face="0.94", edge="0.35")
    ax.text(
        out_x + out_w / 2,
        out_y + out_h * 0.62,
        "Outputs: clean_ecg_normalized , stage3_preprocessed",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.text(
        out_x + out_w / 2,
        out_y + out_h * 0.28,
        r"$x^{\mathrm{norm}} \in \mathbb{R}^{T \times C}$",
        ha="center",
        va="center",
        fontsize=10,
    )

    # Inverse (bottom)
    inv_y = 0.75
    _panel(ax, 0.45, inv_y, _W - 0.9, 0.95, face="0.97", edge="0.3")
    ax.text(
        _W / 2,
        inv_y + 0.48,
        r"Inverse (clinical):  $x_{\mathrm{raw}} = x^{\mathrm{norm}} \cdot \mathrm{scale} + \mathrm{median}_{\mathrm{clean}}$"
        + "\nvia invert_anchored_normalization / stage3_to_clinical",
        ha="center",
        va="center",
        fontsize=9.2,
        linespacing=1.35,
    )

    return fig


def export_figure(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    paths: dict[str, Path] = {}
    for ext in ("png", "svg", "pdf"):
        path = out_dir / f"{OUTPUT_STEM}.{ext}"
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.12, "facecolor": "white", "edgecolor": "none"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(path, **kwargs)
        paths[ext] = path
    plt.close(fig)
    return paths


def validate_code_truth() -> None:
    text = _ANCHORED_NORMALIZE_PATH.read_text(encoding="utf-8")
    if "_IQR_EPS = 1e-8" not in text:
        raise AssertionError("Diagram epsilon does not match anchored_normalize._IQR_EPS")
    if "_TIME_AXIS = 0" not in text:
        raise AssertionError("Diagram time axis does not match anchored_normalize._TIME_AXIS")
    if "def apply_stage3_anchored" not in text:
        raise AssertionError("Missing active entry point apply_stage3_anchored")
    if "invert_anchored_normalization" not in text:
        raise AssertionError("Missing invert_anchored_normalization")


def validate_outputs(paths: dict[str, Path]) -> None:
    validate_code_truth()
    for path in paths.values():
        if not path.is_file() or path.stat().st_size < 100:
            raise RuntimeError(f"Invalid export: {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Stage 3 anchored normalization math diagram")
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(_PROJECT_ROOT / "outputs" / "stage3" / "diagrams"),
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    scripts_archive = _PROJECT_ROOT / "outputs" / "stage3" / "scripts"
    scripts_archive.mkdir(parents=True, exist_ok=True)

    paths = export_figure(out_dir)
    validate_outputs(paths)
    shutil.copy2(Path(__file__), scripts_archive / Path(__file__).name)

    print("Stage 3 diagram generation complete.")
    for ext, path in paths.items():
        print(f"  [{ext.upper()}] {path.resolve()}")


if __name__ == "__main__":
    main()

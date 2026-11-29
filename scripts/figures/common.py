"""Shared paths, print widths and matplotlib style of the paper figures (drawn at final size: 190 mm or 90 mm)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                             # repository root
OUT = ROOT / "outputs" / "figures"                 # vector PDFs
PREVIEW = OUT / "preview"                          # PNG renderings for visual checks
ASSETS = HERE / "tikz" / "assets"
RESULTS = ROOT / "results"
TEST = RESULTS / "test"
DATA = RESULTS / "figure_data"
DIG = ROOT / "digitization"
sys.path.insert(0, str(ROOT / "src"))
MM = 1 / 25.4
FULL, HALF = 190 * MM, 90 * MM
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2",
      "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F", "light": "#EDEDED"}
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "legend.frameon": False, "mathtext.fontset": "dejavusans",
})


def panel(ax, letter, dx_mm=-9.0, dy_mm=1.5):
    """Bold panel letter at a fixed physical offset from the top-left corner of an axes."""
    fig = ax.figure
    box = ax.get_position()
    w, h = fig.get_size_inches()
    fig.text(box.x0 + dx_mm * MM / w, box.y1 + dy_mm * MM / h, f"({letter})", fontsize=10, fontweight="bold", va="bottom")


TIGHT = {"bbox_inches": "tight", "pad_inches": 0.10}     # nothing may be cut at the page edge


def save(fig, name):
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", **TIGHT)
    fig.savefig(PREVIEW / f"{name}.png", dpi=220, **TIGHT)
    plt.close(fig)
    print("wrote", name)

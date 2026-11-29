"""Schematic figures: simulator, network, building blocks and model variants (tikz/*.tex) with their two data assets.

Needs pdflatex, pdftocairo and pdfinfo on the PATH.  Run:  python scripts/figures/diagrams.py
"""
import shutil
import subprocess

import numpy as np

from common import ASSETS, DATA, HERE, LEADS, MM, OUT, PREVIEW, plt

d = np.load(DATA / "examples_data.npz")          # same record as the ECG thumbnails in tikz/assets

fig = plt.figure(figsize=(26 * MM, 12 * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(d["el90_rel"].T, aspect="auto", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
ax.axis("off")
fig.savefig(ASSETS / "cmap_plain.png", dpi=600)
plt.close(fig)

fig, ax = plt.subplots(figsize=(34 * MM, 20 * MM))
fig.subplots_adjust(left=0.15, right=0.99, bottom=0.27, top=0.95)
ax.bar(np.arange(12), d["el90_sev"], 0.7, color="#E69F00")
ax.set_xticks(range(12), LEADS, rotation=90, fontsize=7)
ax.set_ylim(0, 1); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"], fontsize=7); ax.tick_params(length=1.5, pad=1)
fig.savefig(ASSETS / "severity.pdf")
plt.close(fig)

TIKZ = HERE / "tikz"
BUILD = TIKZ / "build"
BUILD.mkdir(exist_ok=True)
PREVIEW.mkdir(parents=True, exist_ok=True)
for name in ("simulator", "network", "blocks", "evolution"):
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={BUILD.name}", f"{name}.tex"],
                       cwd=TIKZ, capture_output=True, text=True, errors="replace")
    if r.returncode:
        raise SystemExit(f"{name}: LaTeX failed\n{r.stdout[-3000:]}")
    shutil.copy(BUILD / f"{name}.pdf", OUT / f"{name}.pdf")
    subprocess.run(["pdftocairo", "-png", "-r", "220", "-singlefile", str(OUT / f"{name}.pdf"), str(PREVIEW / name)], check=True)
    info = subprocess.run(["pdfinfo", str(OUT / f"{name}.pdf")], capture_output=True, text=True).stdout
    size = next(l for l in info.splitlines() if l.startswith("Page size")).split()
    w_mm = float(size[2]) / 72 * 25.4
    print(f"{name}: natural width {w_mm:.0f} mm -> text scale at 190 mm = {190 / w_mm:.2f}")

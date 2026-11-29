"""Build the paper figures into outputs/figures/ (vector PDF, PNG previews in preview/).

  python scripts/figures/build_figures.py              figures that need only the files in results/
  python scripts/figures/build_figures.py --cohort     also the three external-cohort figures (needs the restricted dataset)

diagrams.py and tikz/ draw the schematic figures (pdflatex and Poppler required), maps.py the lead-off and corruption maps,
plots.py the result figures and cohort.py the external-cohort figures.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ("diagrams.py", "maps.py", "plots.py") + (("cohort.py",) if "--cohort" in sys.argv[1:] else ()):
    subprocess.run([sys.executable, str(HERE / script)], check=True, cwd=HERE)

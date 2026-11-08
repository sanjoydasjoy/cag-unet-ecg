"""Recompute the rhythm check of every digitized 3x4+1 sheet from the saved signals and update the report (no image work).

  python scripts/update_rhythm_checks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ecgdig.trace import rhythm_check  # noqa: E402


def main() -> None:
    path = ROOT / "data/digitize_report.csv"
    rep = pd.read_csv(path)
    rep["rhythm_lead"] = ""
    for i, row in rep.iterrows():
        z = np.load(ROOT / "data/signals" / f"{row['file']}.npz")
        rep.loc[i, ["rhythm_corr", "rhythm_rmse_mv", "rhythm_lag_ms"]] = np.nan
        if z["rhythm"].size:
            c = rhythm_check(z["signals"], z["rhythm"])
            if c:
                rep.loc[i, "rhythm_corr"] = round(c["rhythm_vs_lead_corr"], 3)
                rep.loc[i, "rhythm_rmse_mv"] = round(c["rhythm_vs_lead_rmse_mv"], 4)
                rep.loc[i, "rhythm_lag_ms"] = c["rhythm_lag_ms"]
                rep.loc[i, "rhythm_lead"] = c["rhythm_lead"]
    rep.to_csv(path, index=False)
    print("updated", len(rep))


if __name__ == "__main__":
    main()

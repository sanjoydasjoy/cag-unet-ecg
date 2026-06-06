from __future__ import annotations

import pandas as pd

from thesis_pipeline.config import load_config


def main() -> int:
    _, paths = load_config()
    df = pd.read_csv(paths.ptbxl_database_csv, index_col="ecg_id")

    print("PTB-XL metadata summary")
    print("Records:", len(df))
    print("Patients:", df.patient_id.nunique() if "patient_id" in df.columns else "(missing col)")

    for col in ("filename_lr", "filename_hr", "strat_fold"):
        print(f"Has {col}:", col in df.columns)

    print("Fold counts (if available):")
    if "strat_fold" in df.columns:
        print(df.strat_fold.value_counts().sort_index())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

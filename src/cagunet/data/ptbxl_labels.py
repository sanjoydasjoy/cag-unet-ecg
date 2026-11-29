from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pandas as pd


def load_scp_statements(scp_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(scp_csv, index_col=0)
    if "diagnostic_class" not in df.columns:
        raise ValueError("scp_statements.csv missing diagnostic_class column")
    return df[df["diagnostic"] == 1].copy()


def parse_scp_codes(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except Exception as exc:  # pragma: no cover - bad source rows
            raise ValueError(f"Could not parse scp_codes value: {value!r}") from exc
        if isinstance(parsed, dict):
            return parsed
    raise TypeError(f"Unsupported scp_codes value type: {type(value)!r}")


def aggregate_diagnostic_superclass(scp_codes: Any, agg_df: pd.DataFrame) -> list[str]:
    labels: list[str] = []
    codes = parse_scp_codes(scp_codes)
    for key in codes.keys():
        if key in agg_df.index:
            label = str(agg_df.loc[key].diagnostic_class)
            if label not in labels:
                labels.append(label)
    return labels


def diagnostic_primary_label(scp_codes: Any, agg_df: pd.DataFrame) -> str:
    labels = aggregate_diagnostic_superclass(scp_codes, agg_df)
    if labels:
        return sorted(labels)[0]
    return "OTHER"

"""Parse PTB-XL free-text noise annotations into per-lead boolean labels.

PTB-XL stores four noise columns (``static_noise``, ``baseline_drift``,
``burst_noise``, ``electrodes_problems``) as free text written by technicians,
mostly in German. Observed conventions handled here:

- lead lists ``"V1,V2"`` and separators ``, ; .`` and whitespace
- ranges in standard lead order, with or without spaces: ``"I-AVF"``,
  ``"I - AVF"``, ``"I --AVL"``, ``"V2 - V4"``, ``"V1-6"``, ``"avl-iii"`` (reversed)
- bare digits continuing a V lead: ``"V5,6"``, ``"v1, 4"``, ``"V1,3,5"``
- concatenated leads: ``"V1V6"``; split lead name ``"V 4"``
- "all leads": ``"alles"``, ``"alle"``, ``"alle Abl."``
- German-keyboard shift typos: ``"V&"`` = V6, ``"V!"`` = V1; ``"ALF"`` read as aVF
- uncertainty marks ``"???"`` (label kept, record flagged ``uncertain``)
- descriptive words (``leicht``, ``mittel``, ``stark``, ``noisy recording``, ...)

A record that is flagged but whose lead set cannot be resolved (e.g. ``"3ES"``,
a bare ``"2"``, or only descriptive words) gets ``resolved=False``. Callers must
use the record-level flag for such records and exclude them from lead-level
evaluation rather than guess.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

LEAD_NAMES: tuple[str, ...] = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
NOISE_COLUMNS: tuple[str, ...] = ("static_noise", "baseline_drift", "burst_noise", "electrodes_problems")

_LEAD_INDEX = {name: i for i, name in enumerate(LEAD_NAMES)}
_ALL_WORDS = {"ALLES", "ALLE"}
_TYPO_MAP = {"ALF": "AVF"}
_LEAD_RE = re.compile(r"^(AVR|AVL|AVF|III|II|I|V[1-6])$")
_CONCAT_V_RE = re.compile(r"^(V[1-6])(V[1-6])$")


@dataclass(frozen=True)
class ParsedNoiseAnnotation:
    """Lead-level parse of one annotation string."""

    flagged: bool
    leads: tuple[bool, ...] = field(default_factory=lambda: (False,) * len(LEAD_NAMES))
    resolved: bool = True
    uncertain: bool = False
    unresolved_tokens: tuple[str, ...] = ()

    def lead_mask(self) -> np.ndarray:
        return np.asarray(self.leads, dtype=bool)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip() == ""


def _canonical_lead(token: str) -> str | None:
    tok = _TYPO_MAP.get(token, token)
    return tok if _LEAD_RE.match(tok) else None


def _expand_range(start: str, end: str) -> list[int] | None:
    a = _canonical_lead(start)
    b = _canonical_lead(end)
    if a is None or b is None:
        return None
    ia, ib = _LEAD_INDEX[a], _LEAD_INDEX[b]
    lo, hi = min(ia, ib), max(ia, ib)
    return list(range(lo, hi + 1))


def parse_noise_annotation(value: Any) -> ParsedNoiseAnnotation:
    """Parse one PTB-XL noise annotation cell."""
    if _is_missing(value):
        return ParsedNoiseAnnotation(flagged=False)

    text = str(value).upper()
    uncertain = "?" in text
    text = text.replace("?", " ")
    text = text.replace("V!", "V1").replace("V&", "V6")
    # "V 4" -> "V4"; "I - AVF" / "I --AVL" -> "I-AVF"
    text = re.sub(r"\bV\s+(\d)\b", r"V\1", text)
    text = re.sub(r"\s*-+\s*", "-", text)

    tokens = [t for t in re.split(r"[,\s;]+", text) if t]
    mask = [False] * len(LEAD_NAMES)
    unresolved: list[str] = []
    any_lead = False
    last_was_v = False

    for raw_tok in tokens:
        tok = raw_tok.strip(".!")
        if not tok:
            continue
        if tok in _ALL_WORDS:
            mask = [True] * len(LEAD_NAMES)
            any_lead = True
            last_was_v = False
            continue

        dotted = [p for p in tok.split(".") if p]
        if len(dotted) > 1 and all(_canonical_lead(p) for p in dotted):
            for p in dotted:
                mask[_LEAD_INDEX[_canonical_lead(p)]] = True  # type: ignore[index]
            any_lead = True
            last_was_v = _canonical_lead(dotted[-1]).startswith("V")  # type: ignore[union-attr]
            continue

        if "-" in tok:
            parts = [p for p in tok.split("-") if p]
            if len(parts) == 2:
                start, end = parts
                if start.startswith("V") and end.isdigit():
                    end = f"V{end}"
                idx = _expand_range(start, end)
                if idx is not None:
                    for i in idx:
                        mask[i] = True
                    any_lead = True
                    last_was_v = LEAD_NAMES[idx[-1]].startswith("V")
                    continue
            unresolved.append(raw_tok)
            last_was_v = False
            continue

        concat = _CONCAT_V_RE.match(tok)
        if concat:
            mask[_LEAD_INDEX[concat.group(1)]] = True
            mask[_LEAD_INDEX[concat.group(2)]] = True
            any_lead = True
            last_was_v = True
            continue

        lead = _canonical_lead(tok)
        if lead is not None:
            mask[_LEAD_INDEX[lead]] = True
            any_lead = True
            last_was_v = lead.startswith("V")
            continue

        if tok.isdigit() and last_was_v and 1 <= int(tok) <= 6:
            mask[_LEAD_INDEX[f"V{int(tok)}"]] = True
            continue

        if tok.isalpha() and tok != "V":
            # Descriptive word (leicht, mittel, stark, noisy, recording, drift, ...).
            continue
        unresolved.append(raw_tok)
        last_was_v = False

    return ParsedNoiseAnnotation(
        flagged=True,
        leads=tuple(mask),
        resolved=bool(any_lead),
        uncertain=uncertain,
        unresolved_tokens=tuple(unresolved),
    )


def build_noise_label_table(metadata: pd.DataFrame) -> pd.DataFrame:
    """Return one row per record with per-noise-type and combined lead labels.

    Columns:
      ``<noise>_flag`` (bool), ``<noise>_resolved`` (bool), ``<noise>_uncertain`` (bool),
      ``<noise>_<LEAD>`` (bool) for each noise column and lead;
      ``any_noise_flag``, ``any_noise_<LEAD>`` (union over noise types),
      ``lead_labels_resolved`` (every flagged column resolved), ``labels_uncertain``,
      ``pacemaker``.
    """
    missing = [c for c in NOISE_COLUMNS if c not in metadata.columns]
    if missing:
        raise ValueError(f"PTB-XL metadata is missing noise columns: {missing}")

    rows: list[dict[str, Any]] = []
    for ecg_id, row in metadata.iterrows():
        out: dict[str, Any] = {"ecg_id": int(ecg_id)}
        any_mask = np.zeros(len(LEAD_NAMES), dtype=bool)
        any_flag = False
        all_resolved = True
        any_uncertain = False
        for col in NOISE_COLUMNS:
            parsed = parse_noise_annotation(row[col])
            out[f"{col}_flag"] = parsed.flagged
            out[f"{col}_resolved"] = parsed.resolved if parsed.flagged else True
            out[f"{col}_uncertain"] = parsed.uncertain
            mask = parsed.lead_mask()
            for i, lead in enumerate(LEAD_NAMES):
                out[f"{col}_{lead}"] = bool(mask[i])
            if parsed.flagged:
                any_flag = True
                any_mask |= mask
                all_resolved = all_resolved and parsed.resolved
                any_uncertain = any_uncertain or parsed.uncertain
        out["any_noise_flag"] = any_flag
        for i, lead in enumerate(LEAD_NAMES):
            out[f"any_noise_{lead}"] = bool(any_mask[i])
        out["lead_labels_resolved"] = all_resolved
        out["labels_uncertain"] = any_uncertain
        out["pacemaker"] = not _is_missing(row["pacemaker"]) if "pacemaker" in metadata.columns else False
        rows.append(out)
    return pd.DataFrame(rows).set_index("ecg_id")

"""Deterministic header removal and non-identifying field extraction.

Why a whole-band blackout instead of per-line boxes: OCR misses lines that the photo crops at its edge, misreads bold
or tilted text and drops spaces, so line-by-line redaction left dates, hospital names and a name fragment visible on
several sheets. The header band (everything above the first row of traces) never contains waveform data, so it is
blacked out completely. What the digitization check needs from it (device rate / PR / QRS / QT, interpretation
statements, age, sex) is read by OCR from the ORIGINAL header and stored in the metadata table instead of staying in the
image. Those values are marked unverified until a human has checked a sample against the original sheets.
"""

from __future__ import annotations

import re

import numpy as np

from .phi import AGE, ANCHOR, DATE, SEX, TIME, Line, classify_line

DEFAULT_BAND = 0.22  # fraction of the image height; lowered when traces start higher
LEAD_LABEL = re.compile(r"^\W*(avr|avl|avf|v\s?[1-6])\W*$", re.I)  # printed inside the traces: marks where the waveforms start
STATEMENT_WORDS = re.compile(
    r"rhythm|tachycardia|bradycardia|\becg\b|normal|abnormal|block|infarct|hypertrophy|enlargement|axis|deviation|"
    r"\bST\b|T\s*wave|voltage|criteria|pattern|fibrillation|flutter|ischemi|injury|repolarization|reversal|borderline|"
    r"otherwise|undetermined|possible|probable|consider|sinus|atrial|ventricular|premature|complexes|LVH|cornell|"
    r"conduction|delay|pacemaker|paced|suggests|QTc|prolonged|low\s*voltage|poor\s*data|interpretation|critical",
    re.I,
)


def header_bottom(lines: list[Line], height: int) -> tuple[int, float | None]:
    """Pixel row where the black band ends, and the relative height of the first lead label (None: no label read).

    The label of row 1 (aVR / V1 ...) sits at the trace baseline; tall peaks reach up to ~8 % of the height above it, so
    the band is kept at least that far above the label. A sheet without a readable label gets the default band and is
    flagged for review."""
    band = int(DEFAULT_BAND * height)
    firsts = [ln.y1 for ln in lines if LEAD_LABEL.match(ln.text) and ln.y1 > 0.10 * height]
    if not firsts:
        return band, None
    first = min(firsts)
    return min(band, max(int(0.08 * height), first - int(0.08 * height))), first / height


def blackout_band(rgb: np.ndarray, bottom: int) -> np.ndarray:
    out = rgb.copy()
    out[:bottom] = 0
    return out


RANGES = {"heart_rate": (20, 300), "pr_ms": (60, 450), "qrs_ms": (40, 260), "qt_ms": (150, 800), "qtc_ms": (200, 800)}
# Labels as OCR really reads them on phone photos ("OT/QTc-Baz", "2RS.duration", "R:interval")
LABEL_PR = re.compile(r"\bP\s*R\b(?!\s*/)|[PR]\W*interval|^\W*PR\W*$", re.I)
LABEL_QRS = re.compile(r"[Q2O]?RS\W*dur|^\W*QRS\W*$|\bQRS\s*[:\uff1a]", re.I)
LABEL_QT = re.compile(r"[QO0]T\s*/\s*[QO0]T?c", re.I)
MS_VALUE = re.compile(r"(\d{2,3})\s*m\s*s", re.I)
PAIR = re.compile(r"(\d{3})\s*/\s*(\d{3})")
BARE = re.compile(r"(?<![\d/.])(\d{2,3})(?![\d/.])")


def _row_text(lines: list[Line], ref: Line) -> str:
    """Text of the printed row of ``ref``, left to right. The tolerance is generous because a flattened photo can still tilt a row."""
    tol = 1.0 * max(ref.h, 12)
    yc = (ref.y1 + ref.y2) / 2
    row = sorted((ln for ln in lines if abs((ln.y1 + ln.y2) / 2 - yc) < tol), key=lambda ln: ln.x1)
    return " ".join(ln.text.strip() for ln in row)


def _in_range(key: str, value: int | None) -> int | None:
    if value is None:
        return None
    low, high = RANGES[key]
    return value if low <= value <= high else None


def _after_label(row: str, label: re.Pattern, value: re.Pattern) -> int | None:
    m = label.search(row)
    tail = row[m.end() :] if m else row
    found = value.search(tail)
    return int(found.group(1)) if found else None


def _num(pattern: str, text: str) -> int | None:
    m = re.search(pattern, text, re.I)
    return int(m.group(1)) if m else None


def read_fields(lines: list[Line]) -> dict:
    """Age, sex and device measurements from header OCR lines. Tolerant of OCR slips; values outside a sane range count as not read."""
    out: dict = {"age_years": None, "sex": None, "heart_rate": None, "pr_ms": None, "qrs_ms": None, "qt_ms": None,
                 "qtc_ms": None, "no_signal": False}
    all_text = " | ".join(ln.text for ln in lines)
    age = _num(r"(\d{1,3})\s*(?:years?|yrs?)", all_text)
    out["age_years"] = age if age is not None and age <= 110 else None
    if re.search(r"\bfemale\b", all_text, re.I):
        out["sex"] = "F"
    elif re.search(r"\bmale\b", all_text, re.I):
        out["sex"] = "M"
    out["no_signal"] = bool(re.search(r"no\s*QRS\s*complexes", all_text, re.I))
    out["heart_rate"] = _in_range("heart_rate", _num(r"(\d{2,3})\s*bpm", all_text))
    for ln in lines:
        t = ln.text.strip()
        row = _row_text(lines, ln)
        if out["heart_rate"] is None and re.search(r"^\W*HR", t, re.I):
            out["heart_rate"] = _in_range("heart_rate", _after_label(row, re.compile(r"HR", re.I), BARE))
        if out["heart_rate"] is None and re.search(r"ent\W*rate", t, re.I):
            out["heart_rate"] = _in_range("heart_rate", _after_label(row, re.compile(r"rate", re.I), BARE))
        if out["pr_ms"] is None and LABEL_PR.search(t):
            value = _after_label(row, LABEL_PR, MS_VALUE) or _after_label(row, LABEL_PR, BARE)
            out["pr_ms"] = _in_range("pr_ms", value)
        if out["qrs_ms"] is None and LABEL_QRS.search(t):
            value = _after_label(row, LABEL_QRS, MS_VALUE) or _after_label(row, LABEL_QRS, BARE)
            out["qrs_ms"] = _in_range("qrs_ms", value)
        if out["qt_ms"] is None and LABEL_QT.search(t):
            m = PAIR.search(row)
            if m:
                out["qt_ms"], out["qtc_ms"] = _in_range("qt_ms", int(m.group(1))), _in_range("qtc_ms", int(m.group(2)))
    return out


def statements(lines: list[Line], anchor_x: int | None) -> str:
    """Printed interpretation lines, only those made of ECG-interpretation vocabulary and no identifier pattern."""
    keep = []
    for ln in sorted(lines, key=lambda l: (l.y1, l.x1)):
        t = ln.text.strip()
        if classify_line(ln, None) or DATE.search(t) or TIME.search(t) or AGE.search(t) or SEX.match(t):
            continue
        if ANCHOR.search(t):
            continue
        if STATEMENT_WORDS.search(t) and len(t) > 3 and not re.search(r"ms$|bpm", t, re.I):
            keep.append(t)
    return " ; ".join(keep)


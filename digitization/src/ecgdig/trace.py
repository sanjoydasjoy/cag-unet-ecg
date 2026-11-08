"""Turn one flattened sheet into 12-lead signals: find the rows, follow each trace by dynamic programming, cut it into leads by layout.

Layouts live in a small registry, so a new printer means one new entry and not new code. Every lead comes with quality numbers, and
reference-free checks are computed where the sheet allows them: the rhythm strip against the same seconds of lead II, Einthoven's law
(I + III = II) and aVR + aVL + aVF = 0. A failed lead must look failed: nothing here smooths a bad trace into a plausible one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from .layout import SheetLayout, ink_profile, trace_mask

FS = 500
DURATION_S = 10.0
SPEED_MM_S = 25.0
GAIN_MM_MV = 10.0
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
JOINT_12x1 = True  # 12 x 1 sheets: track the packed rows together (follow_rows_jointly); False = the older row-by-row tracker
JOINT_ROWS = 6  # how many top rows (the limb leads, printed close together on SE-12) are tracked jointly; the spaced V rows go one by one


@dataclass(frozen=True)
class LeadSlot:
    lead: str
    row: int
    start_s: float
    end_s: float


def _grid_3x4() -> tuple[LeadSlot, ...]:
    names = (("I", "aVR", "V1", "V4"), ("II", "aVL", "V2", "V5"), ("III", "aVF", "V3", "V6"))
    return tuple(LeadSlot(n, r, c * 2.5, (c + 1) * 2.5) for r, row in enumerate(names) for c, n in enumerate(row))


LAYOUTS: dict[str, dict] = {
    "3x4+1": {"rows": 4, "slots": _grid_3x4(), "rhythm": ("strip", 3)},  # GE MAC 5 / MAC 2000
    "12x1": {"rows": 12, "slots": tuple(LeadSlot(n, i, 0.0, 10.0) for i, n in enumerate(LEADS)), "rhythm": None},  # EDAN SE-12
}


@dataclass
class Digitized:
    signals: np.ndarray  # (5000, 12) mV, NaN where the sheet does not show that lead
    rhythm: np.ndarray | None  # (5000,) mV of the rhythm strip
    baselines: list[int]
    lead_quality: dict[str, dict] = field(default_factory=dict)
    checks: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    offsets: dict[str, float] = field(default_factory=dict)  # mV removed from each lead's piece (its printed position on the sheet)


def row_baselines(mask: np.ndarray, layout: SheetLayout, n_rows: int, spacing_mm: float = 4.0) -> list[int]:
    """Row positions: the printed pulses first, then the horizontal ink profile (a trace is flat most of the time, so a row is a peak)."""
    h, w = mask.shape
    if n_rows == 4:
        return _four_rows(mask, layout)
    x0 = round(max([p.x_right for p in layout.pulses], default=int(0.03 * w)) + 8 * layout.px_per_mm_x)
    profile = mask[:, x0 : int(0.95 * w)].mean(axis=1)
    win = max(3, round(0.6 * layout.px_per_mm_y))
    smooth = np.convolve(profile, np.ones(win) / win, mode="same")
    # the rows start at the first pulse; without pulses, below the typical header
    top = max(0, min((p.y_top for p in layout.pulses), default=int(0.25 * h)) - round(3 * layout.px_per_mm_y))
    bottom = int(0.97 * h)
    spacing = round(spacing_mm * layout.px_per_mm_y)
    peaks, props = find_peaks(smooth[top:bottom], distance=spacing, prominence=0.005)
    peaks = peaks + top
    if spacing_mm < 4.0:
        # clean trace map: profile peaks are the rows; a pulse foot replaces the peak next to it (it is the exact baseline) instead
        # of adding a second row 2 mm away
        snap = 3 * layout.px_per_mm_y
        cand = [(float(props["prominences"][k]), int(y)) for k, y in enumerate(peaks)]
        for f in (p.y_bottom for p in layout.pulses):
            near = [i for i, (_, y) in enumerate(cand) if abs(y - f) <= snap]
            if near:
                i = min(near, key=lambda i: abs(cand[i][1] - f))
                cand[i] = (cand[i][0] + 1.0, int(f))
            else:
                cand.append((1.0, int(f)))
        rows = []
        for _, y in sorted(cand, reverse=True):
            if len(rows) >= n_rows:
                break
            if all(abs(y - r) >= spacing for r in rows):
                rows.append(y)
        return sorted(rows)
    rows = [p.y_bottom for p in layout.pulses]
    for k in np.argsort(-props["prominences"]):  # add profile peaks no pulse explains, strongest first, until the layout has its rows
        if len(rows) >= n_rows:
            break
        y = int(peaks[k])
        if all(abs(y - r) >= spacing for r in rows):
            rows.append(y)
    return sorted(rows)[: n_rows]


def twelve_rows(mask: np.ndarray, layout: SheetLayout, spacing_mm: float = 4.0) -> tuple[list[int], list[str]]:
    """SE-12 arranges its rows per record, so there is no template. Pulses are reliable where rows are apart (the V leads), so rows are taken
    from the pulses, and only what is missing comes from the ink profile. A row not backed by a pulse is reported, because a false row
    above V1 would shift the lead names of the limb leads."""
    rows = row_baselines(mask, layout, 12, spacing_mm)
    feet = [p.y_bottom for p in layout.pulses]
    tol = 3 * layout.px_per_mm_y
    inferred = sum(1 for r in rows if all(abs(r - f) > tol for f in feet))
    flags = [f"ROWS_WITHOUT_PULSE_{inferred}"] if inferred else []
    return rows, flags


def _four_rows(mask: np.ndarray, layout: SheetLayout) -> list[int]:
    """GE rows are evenly spaced. With two or more pulses the spacing and phase come from them (the pulse foot is the baseline exactly), and
    the ink profile only decides which row is which; otherwise the best-fitting evenly spaced rows are used."""
    feet = sorted(p.y_bottom for p in layout.pulses)
    if len(feet) == 4 and min(np.diff(feet)) > 20 * layout.px_per_mm_y:
        return feet  # all four printed: spacing need not be exactly even
    if len(feet) < 2:
        return list(layout.row_fit)
    gaps = np.diff(feet)
    min_gap = 20 * layout.px_per_mm_y
    gaps = gaps[gaps > min_gap]
    if len(gaps) == 0:
        return list(layout.row_fit)
    spacing = float(np.min(gaps))
    profile = ink_profile(mask, layout.px_per_mm_y)
    h = len(profile)
    half = round(2 * layout.px_per_mm_y)
    best, best_score = list(layout.row_fit), -1.0
    for offset in range(4):
        rows = [round(feet[0] + (k - offset) * spacing) for k in range(4)]
        if rows[0] < 0.08 * h or rows[-1] > 0.99 * h:
            continue
        score = sum(float(profile[max(0, r - half) : r + half + 1].sum()) for r in rows)
        if score > best_score:
            best, best_score = rows, score
    return best


def _column_runs(col: np.ndarray, y0: int) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate(([0], col.astype(np.int8), [0])))
    return [(int(s) + y0, int(e) + y0) for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])]


def follow_trace(mask: np.ndarray, baseline: int, x0: int, x1: int, y_lo: int, y_hi: int, gap_cost: float = 3.0, pull: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """Dynamic programming over the ink runs of each column. Returns y per column (NaN = no ink) and the share of columns with ink.

    Transition cost: the vertical distance between the runs (zero when they touch, so a steep QRS stays connected). A weak pull to the
    row's baseline keeps the path on its own lead when traces cross. Where the ink fades, a gap state carries the last position forward,
    so the path can cross a gap but cannot reappear somewhere else for free.
    """
    cols = x1 - x0
    runs = [_column_runs(mask[y_lo:y_hi, x], y_lo) for x in range(x0, x1)]
    prev_cost = np.array([0.0])
    prev_runs: list[tuple[int, int]] = [(baseline, baseline + 1)]
    back: list[np.ndarray] = []
    all_runs: list[list[tuple[int, int]]] = []
    for x in range(cols):
        real = runs[x]
        cost = np.full(len(real) + 1, np.inf)
        ptr = np.zeros(len(real) + 1, dtype=np.int32)
        for j, r in enumerate(real):
            local = pull * abs((r[0] + r[1]) / 2 - baseline)
            for i, q in enumerate(prev_runs):
                c = prev_cost[i] + max(0, max(q[0], r[0]) - min(q[1], r[1])) + local  # 0 when the runs overlap
                if c < cost[j]:
                    cost[j], ptr[j] = c, i
        k = int(np.argmin(prev_cost))
        cost[-1], ptr[-1] = prev_cost[k] + gap_cost, k
        cur = real + [prev_runs[k]]  # the gap state stays at the best previous position
        back.append(ptr)
        all_runs.append(cur)
        prev_cost, prev_runs = cost, cur
    j = int(np.argmin(prev_cost))
    chosen: list[tuple[int, int] | None] = [None] * cols
    for x in range(cols - 1, -1, -1):
        chosen[x] = None if j == len(all_runs[x]) - 1 else all_runs[x][j]
        j = int(back[x][j])
    centres = np.array([np.nan if r is None else (r[0] + r[1]) / 2 for r in chosen])
    filled = float(np.isfinite(centres).mean())
    return _peak_values(chosen, centres), np.array(filled)


def follow_rows_jointly(mask: np.ndarray, rows: list[int], starts: list[int], end: int, y_top: int, y_bottom: int,
                        line_px: float, pull: float = 0.02, gap_cost: float = 6.0, max_jump: float = 0.0) -> list[np.ndarray]:
    """Track all rows of a 12 x 1 sheet together, column by column (EDAN SE-12: the limb rows are packed so tightly that their traces
    touch and cross, and one row followed alone jumps onto its neighbour or loses its QRS outside a fixed band).

    Per column, the ink runs (top to bottom) are assigned to the rows in order: row r may not take a run above the run of row r - 1,
    two neighbouring rows may share a run where their traces touch, and a row may take no run (gap). The cost of a run for a row is
    its vertical distance from the row's last run (0 when they overlap) plus a pull to the row's baseline. Solved exactly per column
    by dynamic programming over (row, run). Where a run is shared, each row keeps only the part next to its own last position.
    Returns y per column (NaN = gap) for every row; tall runs (steep strokes) take their end farther from the row level later.
    """
    n = len(rows)
    max_jump = max_jump or 6 * line_px
    x0 = min(starts)
    cols = end - x0
    prev = [(float(b), float(b) + 1) for b in rows]
    lost = [0] * n
    out = [np.full(cols, np.nan) for _ in range(n)]
    ints: list[list[tuple[float, float] | None]] = [[None] * cols for _ in range(n)]
    for xi in range(cols):
        x = x0 + xi
        runs = _column_runs(mask[y_top:y_bottom, x], y_top)
        active = [r for r in range(n) if x >= starts[r]]
        k = len(runs)
        # dp over active rows in order; state = index of the run taken by the last row that took one (or -1)
        INF = 1e18
        best = {-1: (0.0, [])}  # last run index -> (cost, choices)
        for r in active:
            p0, p1 = prev[r]
            new: dict[int, tuple[float, list]] = {}
            for last, (c, ch) in best.items():
                # gap
                cg = c + gap_cost
                if cg < new.get(last, (INF,))[0]:
                    new[last] = (cg, ch + [(r, None)])
                for j in range(max(last, 0), k):
                    a, b = runs[j]
                    d = max(0.0, max(p0, a) - min(p1, b))
                    if d > max_jump:
                        if lost[r] < 4:
                            continue
                        # re-acquire after a gap (faded QRS stroke, wandering baseline): any run is allowed, at a price, so a lost
                        # row comes back instead of staying lost; the order constraint keeps it off its neighbours' traces
                        d = 1.5 * gap_cost + 0.2 * d
                    cost = c + d + pull * abs((a + b) / 2 - rows[r]) / line_px
                    if cost < new.get(j, (INF,))[0]:
                        new[j] = (cost, ch + [(r, j)])
            best = new
        _, choice = min(best.values(), key=lambda t: t[0])
        users: dict[int, list[int]] = {}
        for r, j in choice:
            if j is not None:
                users.setdefault(j, []).append(r)
        for r, j in choice:
            if j is None:
                lost[r] += 1
                continue
            a, b = runs[j]
            if len(users[j]) > 1:  # shared: keep the part of the run next to this row's last position
                p0, p1 = prev[r]
                a, b = max(a, p0 - 2 * line_px), min(b, p1 + 2 * line_px)
                if b <= a:
                    a, b = runs[j]
            prev[r] = (float(a), float(b))
            lost[r] = 0
            ints[r][xi] = (int(a), int(b))
            out[r][xi] = (a + b) / 2
    res = []
    for r in range(n):
        y = _peak_values(ints[r], out[r])
        y[: max(0, starts[r] - x0)] = np.nan
        res.append(y)
    return res


MAX_GAP_S = 0.04  # learned trace maps break up on steep QRS strokes: gaps up to 40 ms are bridged linearly, longer ones stay NaN


def _fill_short_gaps(y: np.ndarray, max_len: int) -> np.ndarray:
    y = y.copy()
    bad = ~np.isfinite(y)
    if not bad.any() or bad.all():
        return y
    idx = np.arange(len(y))
    edges = np.diff(np.concatenate(([0], bad.astype(np.int8), [0])))
    for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
        if b - a <= max_len and a > 0 and b < len(y):
            y[a:b] = np.interp(idx[a:b], [a - 1, b], [y[a - 1], y[b]])
    return y


def _remove_tilt(y: np.ndarray) -> np.ndarray:
    """A photographed row can slope a little (paper not flat, sheet not square): take off a robust straight line, keep the row's level."""
    good = np.nonzero(np.isfinite(y))[0]
    if len(good) < 50:
        return y
    # the slope is measured between medians of the two outer thirds, which QRS spikes do not move
    third = len(good) // 3
    xa, xb = np.median(good[:third]), np.median(good[-third:])
    slope = (np.median(y[good[-third:]]) - np.median(y[good[:third]])) / max(1.0, xb - xa)
    centre = (good[0] + good[-1]) / 2
    return y - slope * (np.arange(len(y)) - centre)


def _peak_values(chosen: list[tuple[int, int] | None], centres: np.ndarray) -> np.ndarray:
    """A tall run is a steep stroke: its value is the end farther from the neighbouring trace level (the peak), not its middle."""
    heights = np.array([np.nan if r is None else r[1] - r[0] for r in chosen])
    if not np.isfinite(heights).any():
        return centres
    width = float(np.nanmedian(heights))  # the line thickness
    y = centres.copy()
    level = _running_level(centres, 41)
    for x, r in enumerate(chosen):
        if r is not None and heights[x] > 2.5 * width:
            y[x] = r[0] if abs(r[0] - level[x]) > abs(r[1] - 1 - level[x]) else r[1] - 1
    return y


def _running_level(y: np.ndarray, win: int) -> np.ndarray:
    filled = y.copy()
    idx = np.nonzero(np.isfinite(filled))[0]
    if len(idx) == 0:
        return filled
    filled = np.interp(np.arange(len(filled)), idx, filled[idx])
    half = win // 2
    return np.array([np.median(filled[max(0, i - half) : i + half + 1]) for i in range(0, len(filled))])


def _resample(values: np.ndarray, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Linear interpolation over short gaps only; longer gaps stay NaN so they are reported, not invented."""
    good = np.isfinite(values)
    if good.sum() < 2:
        return np.full(len(t), np.nan)
    out = np.interp(t, x[good], values[good], left=np.nan, right=np.nan)
    gaps = np.interp(t, x, (~good).astype(float), left=1.0, right=1.0)
    out[gaps > 0.5] = np.nan
    return out


def digitize(rgb: np.ndarray, layout: SheetLayout, mask: np.ndarray | None = None) -> Digitized:
    """``mask``: optional trace mask to use instead of the classical one (e.g. Open-ECG-Digitizer's signal map, scripts/oed_signal_masks.py)."""
    spec = LAYOUTS[layout.layout]
    n_rows = spec["rows"]
    clean_mask = mask is not None  # a learned trace map has no grid residue: packed limb rows can be told apart at 2 mm
    if mask is None:
        mask = trace_mask(rgb)
    h, w = mask.shape
    flags: list[str] = []
    if n_rows == 12:
        rows, row_flags = twelve_rows(mask, layout, 2.0 if clean_mask else 4.0)
        flags.extend(row_flags)
    else:
        rows = row_baselines(mask, layout, n_rows)
    if len(rows) < n_rows:
        flags.append(f"ROWS_FOUND_{len(rows)}_OF_{n_rows}")
    px_s = layout.px_per_mm_x * SPEED_MM_S
    px_mv = layout.px_per_mm_y * GAIN_MM_MV
    if layout.pulses:
        x_start = int(np.median([p.x_right for p in layout.pulses])) + round(1.0 * layout.px_per_mm_x)
    else:
        x_start = int(0.05 * w)
        flags.append("NO_PULSE_START_GUESSED")
    if x_start + round(DURATION_S * px_s) > w + 2 * layout.px_per_mm_x:
        flags.append("SHEET_SHORTER_THAN_10S")
    tgrid = np.arange(int(DURATION_S * FS)) / FS
    row_y: dict[int, np.ndarray] = {}
    row_fill: dict[int, float] = {}
    row_times: dict[int, np.ndarray] = {}
    if n_rows == 12 and JOINT_12x1 and len(rows) == 12:
        rows_all = rows
        rows = rows_all[:JOINT_ROWS]
        starts = []
        for base in rows:
            own = [p.x_right for p in layout.pulses if abs(p.y_bottom - base) <= 3 * layout.px_per_mm_y]
            starts.append((own[0] + round(1.0 * layout.px_per_mm_x)) if own else x_start)
        end = min(w, min(starts) + round(DURATION_S * px_s))
        heights = [r[1] - r[0] for x in range(min(starts), end, 25) for r in _column_runs(mask[rows[0]:rows[-1], x], 0)]
        line_px = float(np.median(heights)) if heights else 3.0
        below = rows_all[JOINT_ROWS] if len(rows_all) > JOINT_ROWS else rows[-1] + round(30 * layout.px_per_mm_y)
        ys = follow_rows_jointly(mask, rows, starts, end, max(0, rows[0] - round(15 * layout.px_per_mm_y)),
                                 min(h, rows[-1] + (below - rows[-1]) * 3 // 4), line_px)
        x0 = min(starts)
        for r, base in enumerate(rows):
            y = _fill_short_gaps(ys[r][starts[r] - x0 :], round(MAX_GAP_S * px_s))
            y = _remove_tilt(y)
            row_y[r], row_fill[r] = y, float(np.isfinite(y).mean())
            row_times[r] = np.arange(len(y)) / px_s
        rows = rows_all
    for r, base in enumerate(rows):
        if r in row_y:
            continue
        up = rows[r - 1] if r > 0 else max(0, base - round(35 * layout.px_per_mm_y))
        down = rows[r + 1] if r + 1 < len(rows) else min(h, base + round(25 * layout.px_per_mm_y))
        y_lo = max(0, up + (base - up) // 4 if r > 0 else up)
        y_hi = min(h, down - (down - base) // 4 if r + 1 < len(rows) else down)
        # every row starts right after its own pulse: rows are not perfectly aligned on a photographed sheet
        own = [p.x_right for p in layout.pulses if abs(p.y_bottom - base) <= 3 * layout.px_per_mm_y]
        start = (own[0] + round(1.0 * layout.px_per_mm_x)) if own else x_start
        end = min(w, start + round(DURATION_S * px_s))
        y, fill = follow_trace(mask, base, start, end, y_lo, y_hi)
        if clean_mask:
            y = _fill_short_gaps(y, round(MAX_GAP_S * px_s))
        y = _remove_tilt(y)
        row_y[r], row_fill[r] = y, float(fill)
        row_times[r] = (np.arange(start, end) - start) / px_s
    signals = np.full((len(tgrid), 12), np.nan)
    quality: dict[str, dict] = {}
    offsets: dict[str, float] = {}
    for slot in spec["slots"]:
        if slot.row not in row_y:
            quality[slot.lead] = {"ok": False, "reason": "row not found"}
            continue
        base = rows[slot.row]
        mv = (base - row_y[slot.row]) / px_mv
        times = row_times[slot.row]
        keep = (times >= slot.start_s) & (times < slot.end_s)
        tmask = (tgrid >= slot.start_s) & (tgrid < slot.end_s)
        values = _resample(mv[keep], times[keep], tgrid[tmask])
        # the printed baseline varies a little along a row (paper curl): remove the median of this lead's piece
        offset = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
        values = values - offset
        offsets[slot.lead] = offset
        signals[tmask, LEADS.index(slot.lead)] = values
        covered = float(np.isfinite(values).mean())
        quality[slot.lead] = {"ok": covered > 0.8, "covered": round(covered, 3), "row_ink": round(row_fill[slot.row], 3)}
    rhythm = None
    checks: dict[str, float] = {}
    if spec["rhythm"] is not None:
        _lead, row = spec["rhythm"]
        if row in row_y:
            mv = (rows[row] - row_y[row]) / px_mv
            rhythm = _resample(mv, row_times[row], tgrid)
            if np.isfinite(rhythm).any():
                rhythm = rhythm - np.nanmedian(rhythm)
            checks.update(rhythm_check(signals, rhythm))
    checks.update(_limb_checks(signals))
    out = Digitized(signals, rhythm, rows, quality, checks, flags)
    out.offsets = offsets
    return out


def _rmse_corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    good = np.isfinite(a) & np.isfinite(b)
    if good.sum() < 200 or np.std(a[good]) < 1e-6 or np.std(b[good]) < 1e-6:
        return float("nan"), float("nan")
    return float(np.sqrt(np.mean((a[good] - b[good]) ** 2))), float(np.corrcoef(a[good], b[good])[0, 1])


RHYTHM_LEADS = ("II", "V1", "V5")  # the leads GE printers offer for the rhythm strip that occur on these sheets


def rhythm_check(signals: np.ndarray, rhythm: np.ndarray) -> dict:
    """A 3x4+1 sheet prints the same seconds twice: in the strip and in that lead's column, so their difference measures the tracing error.

    Which lead the strip shows differs between sheets (II or V1 are both common), so it is identified as the best match among the usual
    leads and reported. A small time shift between rows is allowed and reported, so correlation is not punished for it and it is not hidden.
    """
    best: dict = {}
    for lead in RHYTHM_LEADS:
        segment = signals[:, LEADS.index(lead)]
        good = np.isfinite(segment)
        if not good.any():
            continue
        for lag in range(-50, 51, 2):  # +- 100 ms at 500 Hz
            r = np.roll(rhythm, lag).copy()
            r[~good] = np.nan
            if np.isfinite(r).sum() < 200:
                continue
            rmse, corr = _rmse_corr(segment - np.nanmedian(segment[good]), r - np.nanmedian(r))
            if np.isfinite(corr) and corr > best.get("rhythm_vs_lead_corr", -2.0):
                best = {"rhythm_vs_lead_corr": corr, "rhythm_vs_lead_rmse_mv": rmse, "rhythm_lag_ms": lag * 1000.0 / FS, "rhythm_lead": lead}
    return best


def _limb_checks(signals: np.ndarray) -> dict[str, float]:
    i, ii, iii = (signals[:, LEADS.index(n)] for n in ("I", "II", "III"))
    avr, avl, avf = (signals[:, LEADS.index(n)] for n in ("aVR", "aVL", "aVF"))
    out: dict[str, float] = {}
    r, c = _rmse_corr(i + iii, ii)
    out["einthoven_rmse_mv"], out["einthoven_corr"] = r, c
    total = avr + avl + avf
    if np.isfinite(total).sum() > 200:
        out["augmented_sum_rmse_mv"] = float(np.sqrt(np.nanmean(total ** 2)))
    return out

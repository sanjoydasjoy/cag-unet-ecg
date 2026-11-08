"""Simulator illustration and digitization overlay figures (single panels, same style as make_figures.py).

Simulator: one clean PTB-XL test record (the one used for the median-severity example, ecg 347); each artifact mechanism switched
on alone through the electrode engine's own configuration (fixed RNG seed, total SNR fixed at 6 dB for the additive mechanisms,
lead-off and reversal forced). Then the full simulator: the electrode severity map (time x electrode) and the lead severity it
produces after projection through the lead equations.

Digitization: one sheet per device, chosen by a fixed rule (the usable sheet at the median Einthoven correlation among usable
sheets). Backgrounds are the released, masked images only.

  python scripts/paper/make_sim_dig_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_figures as mf  # noqa: E402  (style, palette, save)
from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.corruption_electrode.engine import ElectrodeCorruptionEngine  # noqa: E402
from thesis_pipeline.corruption_electrode.lead_matrix import ELECTRODES  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead  # noqa: E402
from thesis_pipeline.experiment.baff_batching import record_path  # noqa: E402

DS = _ROOT.parent
DIG = _ROOT / "digitization"
FS = 500
ECG_ID = 347
LEADS = mf.LEADS


def run_engine(paths, x: np.ndarray, cfg: dict, seed: int = 7):
    eng = ElectrodeCorruptionEngine(fs_hz=FS, noise_pools_dir=paths.noise_pools_dir, rng=np.random.default_rng(seed), noise_split="test")
    return eng.apply(x, cfg)


def sim_figures() -> None:
    _cfg, paths = load_config()
    meta = load_ptbxl_metadata(paths.ptbxl_database_csv)
    x = read_clean_ecg_time_lead(record_path(meta.loc[ECG_ID], paths.ptbxl_root, 500), expected_fs=500)[0].astype(np.float64)
    off = {"lead_off": {"enabled": False}, "reversal": {"enabled": False}, "snr_calibration": None, "snr_db_range": [6, 6]}
    only = lambda k: {**off, "components": {c: c == k for c in ("motion", "emg", "baseline", "powerline")}}  # noqa: E731
    none = {"motion": False, "emg": False, "baseline": False, "powerline": False}
    cases = [("Clean", None), ("Electrode motion", only("motion")), ("Muscle (EMG)", only("emg")),
             ("Baseline wander (respiration, contact)", only("baseline")), ("Powerline, impedance mismatch", only("powerline")),
             ("Lead-off (electrode detaches)", {**off, "components": none, "snr_db_range": [60, 60], "lead_off": {"enabled": True, "prob": 1.0}}),
             ("Cable reversal (LA-RA)", {**off, "components": none, "snr_db_range": [60, 60], "reversal": {"enabled": True, "prob": 1.0, "kind": "LA-RA"}})]
    t = np.arange(len(x)) / FS
    win = (t >= 1) & (t < 5)
    show = ["I", "II", "V2"]
    for lead in show:
        pass
    fig, axes = plt.subplots(len(cases), 1, figsize=(mf.W2, 150 * mf.MM), sharex=True)
    for ax, (name, cfg) in zip(axes, cases):
        y = x if cfg is None else run_engine(paths, x, cfg)[0]
        for k, ld in enumerate(show):
            j = LEADS.index(ld)
            ax.plot(t[win], y[win, j] - 2.2 * k, color=mf.OI["black"] if cfg is None else mf.OI["vermillion"], lw=0.7)
            if cfg is not None:
                ax.plot(t[win], x[win, j] - 2.2 * k, color=mf.OI["grey"], lw=0.5, alpha=0.6, zorder=0)
            if ax is axes[0]:
                ax.text(0.995, 1 - 0.33 * k - 0.1, ld, transform=ax.transAxes, ha="right", fontsize=6)
        ax.text(0.003, 0.96, name, transform=ax.transAxes, va="top", fontsize=6.5, fontweight="bold")
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(ax is axes[-1])
        if ax is not axes[-1]:
            ax.tick_params(axis="x", length=0)
    axes[-1].set_xlabel("Time (s)")
    mf.save(fig, "fig_sim_mechanisms", f"Artifact mechanisms of the electrode-level simulator, each switched on alone, on clean PTB-XL record {ECG_ID} "
            "(leads I, II, V2, seconds 1-5; grey: clean). Additive mechanisms at a total SNR of 6 dB; artifacts are generated per electrode "
            "and reach the 12 leads only through the lead equations, so one faulty electrode corrupts a characteristic set of leads.")

    full_cfg = {"lead_off": {"enabled": True, "prob": 1.0}}
    y, info = run_engine(paths, x, full_cfg, seed=11)
    esev = np.asarray(info["electrode_severity"])
    lsev = np.asarray(info["lead_severity"])
    fig, ax = plt.subplots(figsize=(mf.W1, 52 * mf.MM), constrained_layout=True)
    im = ax.imshow(esev.T, aspect="auto", cmap="magma", vmin=0, vmax=1, extent=[0, len(x) / FS, len(ELECTRODES) - 0.5, -0.5], interpolation="nearest")
    ax.set_yticks(range(len(ELECTRODES)), ELECTRODES); ax.set_xlabel("Time (s)"); ax.set_ylabel("Electrode")
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label("Severity"); cb.outline.set_linewidth(0.5)
    mf.save(fig, "fig_sim_electrode_severity", "Simulator ground truth for one corrupted record: per-electrode artifact severity over time "
            f"(full simulator, lead-off forced; reversal: {info['reversal'] or 'none'}; lead-off: {', '.join(info['lead_off_electrodes']) or 'none'}).")
    fig, ax = plt.subplots(figsize=(mf.W1, 52 * mf.MM), constrained_layout=True)
    im = ax.imshow(lsev.T, aspect="auto", cmap="magma", vmin=0, vmax=1, extent=[0, len(x) / FS, 11.5, -0.5], interpolation="nearest")
    ax.set_yticks(range(12), LEADS); ax.set_xlabel("Time (s)"); ax.set_ylabel("Lead")
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label("Severity"); cb.outline.set_linewidth(0.5)
    mf.save(fig, "fig_sim_lead_severity", "The same record after projection: per-lead severity, the training target of the corruption head. "
            "Electrode faults spread to every lead that uses the electrode, including the Wilson-terminal-referenced chest leads.")
    fig, ax = plt.subplots(figsize=(mf.W2, 46 * mf.MM))
    win2 = (t >= 0) & (t < 10)
    for k, ld in enumerate(["II", "aVL", "V3"]):
        j = LEADS.index(ld)
        ax.plot(t[win2], x[win2, j] - 3 * k, color=mf.OI["grey"], lw=0.5)
        ax.plot(t[win2], y[win2, j] - 3 * k, color=mf.OI["vermillion"], lw=0.6)
        ax.text(-0.15, -3 * k, ld, ha="right", va="center", fontsize=6.5)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("Time (s)")
    mf.save(fig, "fig_sim_full_example", "The same record with the full simulator (all mechanisms together, severity drawn from the "
            "calibrated distribution); grey: clean.")


def dig_figures() -> None:
    q = pd.read_csv(DIG / "data" / "external_quality.csv")
    meta = pd.read_csv(DIG / "data" / "metadata.csv", keep_default_na=False)
    ids = pd.read_csv(DIG / "private" / "id_map.csv")
    meta = meta.merge(ids[["id", "original_file", "batch"]], on=["id", "batch"])
    stem = {r: ("old_" if b == "old" and (DIG / "data" / "signals" / f"old_{Path(f).stem}.npz").exists() else "") + Path(f).stem
            for r, f, b in zip(meta.id, meta.original_file, meta.batch)}
    # GE: usable sheet at the median Einthoven correlation among usable sheets
    g = q[q.digitizer.str.startswith("published") & q.usable & (q.layout == "3x4+1")].sort_values("einthoven_corr").reset_index(drop=True)
    gid = g.id.iloc[len(g) // 2]
    z = np.load(DIG / "data" / "signals_oed" / f"{stem[gid]}.npz")
    rows = z["rows"]
    img = plt.imread(DIG / "data" / "release_images" / f"{gid}.jpg")
    h = img.shape[0]
    fig, ax = plt.subplots(figsize=(mf.W2, 70 * mf.MM))
    ax.imshow(img[int(0.30 * h):], aspect="auto"); ax.axis("off")
    mf.save(fig, "fig_dig_ge_photo", f"Released (masked) photo of GE sheet {gid}, chosen as the well-digitized sheet at the median Einthoven "
            "correlation; header removed.")
    fig, axes = plt.subplots(4, 1, figsize=(mf.W2, 80 * mf.MM), sharex=True)
    names = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"], ["rhythm strip"]]
    for k, ax in enumerate(axes):
        r = rows[k]
        tt = np.linspace(0, 10, len(r))
        ax.plot(tt, r, color=mf.OI["blue"], lw=0.6)
        for c in range(1, 4):
            if k < 3:
                ax.axvline(2.5 * c, color=mf.OI["grey"], lw=0.4, ls=":")
        for c, nm in enumerate(names[k]):
            ax.text(2.5 * c + 0.05 if k < 3 else 0.05, 0.92, nm, transform=ax.get_xaxis_transform(), fontsize=6, va="top")
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(ax is axes[-1])
    axes[-1].set_xlabel("Time (s)")
    mf.save(fig, "fig_dig_ge_signal", f"Digitized rows of GE sheet {gid} (Open-ECG-Digitizer): three 3x4 rows, each lead group 2.5 s, and "
            "the 10 s rhythm strip.")
    # SE-12: our method, trace drawn on the released image
    sys.path.insert(0, str(DIG / "src"))
    import cv2
    from ecgdig.imageio import read_rgb
    from ecgdig.layout import read_layout
    from ecgdig.trace import LAYOUTS, digitize
    se = pd.read_csv(DIG / "data" / "digitize_report_se12_v2.csv")
    se = se[~se.tuned_on & (se.coverage >= 0.9) & (se.einthoven_corr >= 0.7)].sort_values("einthoven_corr").reset_index(drop=True)
    sfile = se.file.iloc[len(se) // 2]
    sid = [k for k, v in stem.items() if v == sfile][0]
    im = read_rgb(DS / "ECG CROPPED" / f"{sfile}.jpg")
    lay = read_layout(im, ocr=False)
    lay.layout = "12x1"
    mask = cv2.imread(str(DIG / "private" / "oed_masks" / f"{sfile}.png"), 0) > 40
    d = digitize(im, lay, mask)
    bg = plt.imread(DIG / "data" / "release_images" / f"{sid}.jpg")
    hh, ww = bg.shape[:2]
    fig, ax = plt.subplots(figsize=(mf.W2, mf.W2 * (hh - int(0.22 * hh)) / ww))
    ax.imshow(bg[int(0.22 * hh):], extent=[0, ww, hh, int(0.22 * hh)])
    pxs, pxm = lay.px_per_mm_x * 25, lay.px_per_mm_y * 10
    x0 = int(np.median([p.x_right for p in lay.pulses])) + round(lay.px_per_mm_x) if lay.pulses else int(0.05 * ww)
    for slot in LAYOUTS["12x1"]["slots"]:
        if slot.row >= len(d.baselines):
            continue
        s = d.signals[:, LEADS.index(slot.lead)]
        idx = np.nonzero(np.isfinite(s))[0]
        if len(idx) == 0:
            continue
        ax.plot(x0 + idx / FS * pxs, d.baselines[slot.row] - (s[idx] + d.offsets.get(slot.lead, 0)) * pxm, color=mf.OI["vermillion"], lw=0.35, alpha=0.9)
    ax.set_xlim(0, ww); ax.set_ylim(hh, int(0.22 * hh)); ax.axis("off")
    mf.save(fig, "fig_dig_se12_overlay", f"EDAN SE-12 sheet {sid} (released, masked image) with the digitized traces drawn on top (orange; learned "
            "trace map, joint tracking of the packed limb rows); the well-digitized sheet at the median Einthoven correlation.")


if __name__ == "__main__":
    sim_figures()
    dig_figures()
    mf.write_index()

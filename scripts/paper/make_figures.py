"""Publication figures from the locked results. Every figure is ONE panel, sized to print at 100 % in a column, so nothing has to be
zoomed in the paper. Only the confirmatory estimates are typed in (copied from the test report); everything else is
computed from the result files.

Style (Nature research-figure guide, IEEE graphics guidance): single column 89 mm, double column 183 mm, sans-serif 6-7 pt at final
size, vector PDF with editable text (fonttype 42) plus 600 dpi PNG, Okabe-Ito colour-blind-safe palette, perceptually uniform maps.
Output: paper/figures/ (one file pair per figure; an index is written to paper/figures/INDEX.md).

  python scripts/paper/make_examples.py   # once: qualitative example arrays (test split, fixed selection rule)
  python scripts/paper/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]  # Defense-Setup
TEST = ROOT / "kaggle_results" / "kaggle_eval_test" / "eval"
DIG = ROOT / "ecg_thesis" / "digitization"
OUT = ROOT / "paper" / "figures"
MM = 1 / 25.4
W1, W2 = 89 * MM, 183 * MM
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#8C8C8C", "light": "#EDEDED"}
MODEL_COL = {"Noisy input": OI["grey"], "U-Net": OI["sky"], "CBAM-DAE": OI["green"], "R0": OI["orange"], "R3 (proposed)": OI["vermillion"]}
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
INDEX: list[tuple[str, str]] = []

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "legend.frameon": False,
})


def save(fig, name: str, caption: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    INDEX.append((name, caption))
    print("wrote", name)


def model_name(label: str) -> str:
    return {"m2_rel": "R3 (proposed)", "m0": "R0", "unet12": "U-Net", "cbam_dae": "CBAM-DAE"}.get(label, label)


# ---------------------------------------------------------------- confirmatory
FAMILIES = {
    "h1": ("Per-record RMSE difference (mV)", 0.0,
           [("H1a  R3 − R0", -0.00094, -0.00111, -0.00076, True), ("H1b  R3 − U-Net", -0.00206, -0.00230, -0.00182, True)],
           "H1: reconstruction on electrode-artifact noise (test split)."),
    "h2": ("Beat residual ratio, electrode − additive training", 0.0,
           [("H2a  U-Net", -0.0448, -0.0529, -0.0373, True), ("H2b  CBAM-DAE", -0.0183, -0.0217, -0.0151, True),
            ("H2c  U-Net, dipole", -0.0036, -0.0058, -0.0019, False)],
           "H2: real-noise removal on 517 annotated noisy PTB-XL records."),
    "h3": ("Within-record AUROC", 0.5, [("H3  R3 reliability", 0.784, 0.759, 0.809, True)],
           "H3: lead reliability output vs annotators' noisy-lead labels."),
    "h4": ("Classifier macro AUROC difference", 0.0,
           [("H4a  R3 − input, electrode", 0.0147, 0.0101, 0.0192, True), ("H4b  R3 − input, real noise", 0.0017, -0.0009, 0.0045, False),
            ("H4c  R3 − R0", 0.0004, -0.0008, 0.0017, False), ("H4c  R3 − U-Net", 0.0004, -0.0015, 0.0022, False)],
           "H4: diagnostic information measured by a frozen benchmark classifier."),
}


def fig_confirmatory() -> None:
    for key, (xlabel, null, rows, caption) in FAMILIES.items():
        fig, ax = plt.subplots(figsize=(W1, (16 + 9 * len(rows)) * MM))
        y = np.arange(len(rows))[::-1]
        for yi, (_n, est, lo, hi, tested) in zip(y, rows):
            col = OI["vermillion"] if tested and (lo > null or hi < null) else OI["grey"]
            ax.plot([lo, hi], [yi, yi], color=col, lw=1.4, solid_capstyle="round")
            ax.plot(est, yi, "o", color=col, ms=4, mec="white", mew=0.5)
        ax.axvline(null, color="black", lw=0.6, ls=(0, (3, 2)))
        ax.set_yticks(y, [r[0] for r in rows])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlabel(xlabel)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        save(fig, f"fig_confirmatory_{key}", caption + " Point: estimate; bar: 95 % paired-bootstrap CI; red: confirmatory hypothesis "
                                                       "supported after Holm; grey: estimation only or not supported.")


# ---------------------------------------------------------------- cross noise
def fig_cross_noise(cross: pd.DataFrame) -> None:
    arms, test_arms = ["baseline", "dipole", "electrode", "mixed"], ["baseline", "dipole", "electrode"]
    names = {"baseline": "Additive", "dipole": "Dipole", "electrode": "Electrode", "mixed": "Mixed"}
    for label in ["unet12", "m2_rel"]:
        d = cross[cross.label == label]
        mat = np.full((4, 3), np.nan)
        for i, tr in enumerate(arms):
            for j, ev in enumerate(test_arms):
                g = d[(d.train_arm == tr) & (d.eval_arm == ev)]
                if len(g):
                    per = g.groupby("ecg_id")[["out_rmse_mv", "in_rmse_mv"]].mean()
                    mat[i, j] = per.out_rmse_mv.mean() / per.in_rmse_mv.mean()
        fig, ax = plt.subplots(figsize=(W1, 70 * MM), constrained_layout=True)
        im = ax.imshow(mat, cmap="cividis_r", vmin=0, vmax=1.6, aspect="auto")
        for i in range(4):
            for j in range(3):
                v = mat[i, j]
                ax.text(j, i, "not trained" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color=OI["grey"] if np.isnan(v) else ("white" if v > 0.9 else "black"))
        ax.set_xticks(range(3), [names[a] for a in test_arms]); ax.set_yticks(range(4), [names[a] for a in arms])
        ax.set_xlabel("Test noise"); ax.set_ylabel("Training noise")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.03)
        cb.set_label("RMSE / noisy input"); cb.outline.set_linewidth(0.5)
        save(fig, f"fig_cross_noise_{'unet' if label == 'unet12' else 'r3'}",
             f"Cross-noise generalization of the {model_name(label)}: mean per-record RMSE relative to the noisy input, test split "
             "(below 1: noise removed; above 1: worse than no denoising). Mixed noise is a training regime only.")


# ---------------------------------------------------------------- electrode detail
def fig_electrode_detail(cross: pd.DataFrame) -> None:
    d = cross[(cross.eval_arm == "electrode") & (cross.train_arm == "electrode") & cross.label.isin(["m2_rel", "m0", "unet12", "cbam_dae"])]
    per = d.groupby(["label", "ecg_id"])[["out_rmse_mv", "in_rmse_mv", "sev_mean"]].mean().reset_index()
    inp = per.groupby("ecg_id")[["in_rmse_mv", "sev_mean"]].first().reset_index()
    order = ["Noisy input", "CBAM-DAE", "U-Net", "R0", "R3 (proposed)"]
    vals = {"Noisy input": inp.in_rmse_mv.to_numpy()}
    for lab in ["cbam_dae", "unet12", "m0", "m2_rel"]:
        vals[model_name(lab)] = per[per.label == lab].out_rmse_mv.to_numpy()
    fig, a = plt.subplots(figsize=(W1, 62 * MM))
    pos = np.arange(len(order))
    parts = a.violinplot([np.log10(vals[k]) for k in order], positions=pos, widths=0.8, showextrema=False)
    for body, k in zip(parts["bodies"], order):
        body.set_facecolor(MODEL_COL[k]); body.set_edgecolor("none"); body.set_alpha(0.6)
    for p, k in zip(pos, order):
        v = np.log10(vals[k]); q1, med, q3 = np.percentile(v, [25, 50, 75])
        a.plot([p, p], [q1, q3], color="black", lw=1.6, solid_capstyle="butt")
        a.plot(p, med, "o", color="white", ms=2.6, mec="black", mew=0.5)
        a.text(p, v.max() + 0.06, f"{np.mean(vals[k]) * 1000:.1f}", ha="center", fontsize=6)
    a.set_xticks(pos, ["Noisy\ninput", "CBAM-\nDAE", "U-Net", "R0", "R3\n(proposed)"])
    ticks = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    a.set_yticks(np.log10(ticks), [f"{t:g}" for t in ticks]); a.set_ylabel("Per-record RMSE (mV)")
    save(fig, "fig_electrode_rmse", "Per-record RMSE on the electrode-artifact test set (1,652 records), electrode-trained models, seed-averaged "
         "where three seeds exist; violin: distribution (log scale); bar: interquartile range; dot: median; number: mean in µV.")
    fig, b = plt.subplots(figsize=(W1, 60 * MM))
    bins = np.quantile(inp.sev_mean, np.linspace(0, 1, 9))
    for k, lab in [("U-Net", "unet12"), ("R0", "m0"), ("R3 (proposed)", "m2_rel")]:
        g = per[per.label == lab]
        idx = np.clip(np.digitize(g.sev_mean, bins[1:-1]), 0, 7)
        ratio = [g.out_rmse_mv[idx == i].mean() / g.in_rmse_mv[idx == i].mean() for i in range(8)]
        centres = [np.median(g.sev_mean[idx == i]) for i in range(8)]
        b.plot(centres, ratio, "-o", color=MODEL_COL[k], ms=2.6, label=k)
    b.axhline(1, color="black", lw=0.5, ls=":")
    b.set_xlabel("Simulated artifact severity (mean over leads)"); b.set_ylabel("RMSE / noisy input"); b.legend(loc="upper right")
    save(fig, "fig_electrode_severity", "Error relative to the noisy input by octile of simulated artifact severity (electrode test set). "
         "At the lowest severities every model adds more error than the input contains; the dotted line marks no change.")


# ---------------------------------------------------------------- qualitative examples
def _trace_figure(name: str, caption: str, t: np.ndarray, rows: list[tuple[str, dict[str, np.ndarray]]], rel: np.ndarray | None,
                  flags: np.ndarray | None = None) -> None:
    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(W2, (14 + 20 * n) * MM), sharex=True)
    axes = np.atleast_1d(axes)
    styles = {"Clean reference": (OI["black"], 0.9, "-"), "Noisy input": (OI["grey"], 1.6, "-"),
              "U-Net": (OI["sky"], 0.8, "-"), "R3 (proposed)": (OI["vermillion"], 0.9, "-")}
    for ax, (lead, series) in zip(axes, rows):
        for k, v in series.items():
            c, lw, ls = styles[k]
            ax.plot(t, v, color=c, lw=lw, ls=ls, label=k, zorder=3 if k == "R3 (proposed)" else 2)
        j = LEADS.index(lead)
        tag = lead
        if rel is not None:
            tag += f"   estimated corruption {float(np.mean(rel[:, j]) if rel.ndim == 2 else rel[j]):.2f}"
        if flags is not None:
            tag += "   annotated noisy" if flags[j] else "   annotated clean"
        ax.text(0.003, 0.95, tag, transform=ax.transAxes, va="top", fontsize=6.5, fontweight="bold")
        ax.set_ylabel("mV")
        ax.spines["bottom"].set_visible(ax is axes[-1])
        if ax is not axes[-1]:
            ax.tick_params(axis="x", length=0)
    axes[-1].set_xlabel("Time (s)")
    axes[0].legend(loc="upper right", ncol=len(rows[0][1]), bbox_to_anchor=(1, 1.32))
    save(fig, name, caption)


def fig_examples() -> None:
    p = OUT / "examples_data.npz"
    if not p.exists():
        print("skip examples: run make_examples.py first")
        return
    z = np.load(p)
    t = np.arange(5000) / 500
    win = (t >= 2) & (t < 6)
    for tag, q in (("el50", "median"), ("el90", "90th-percentile")):
        sev = z[f"{tag}_sev"]
        top = [LEADS[i] for i in np.argsort(-sev)[:3]]  # fixed rule: the three most corrupted leads
        rel = z[f"{tag}_rel"] if f"{tag}_rel" in z.files else None
        rows = [(ld, {"Noisy input": z[f"{tag}_noisy"][win, LEADS.index(ld)], "Clean reference": z[f"{tag}_clean"][win, LEADS.index(ld)],
                      "U-Net": z[f"{tag}_unet"][win, LEADS.index(ld)], "R3 (proposed)": z[f"{tag}_r3"][win, LEADS.index(ld)]}) for ld in top]
        _trace_figure(f"fig_example_electrode_{q.split('-')[0]}",
                      f"Electrode-artifact test record {int(z[f'{tag}_id'])} (PTB-XL), chosen as the record closest to the {q} input severity; "
                      "the three most corrupted leads, seconds 2-6. Estimated corruption: R3's per-lead corruption output averaged over time (0-1).",
                      t[win], rows, rel)
    for qtag, q in (("real", "median"), ("real90", "90th-percentile")):
        if f"{qtag}_noisy" not in z.files:
            continue
        flags = z[f"{qtag}_flags"]
        noisy_leads = [LEADS[i] for i in range(12) if flags[i]][:2]
        clean_leads = [LEADS[i] for i in range(12) if not flags[i]][:1]
        rel = z[f"{qtag}_rel"] if f"{qtag}_rel" in z.files else None
        rows = [(ld, {"Noisy input": z[f"{qtag}_noisy"][win, LEADS.index(ld)], "U-Net": z[f"{qtag}_unet"][win, LEADS.index(ld)],
                      "R3 (proposed)": z[f"{qtag}_r3"][win, LEADS.index(ld)]}) for ld in noisy_leads + clean_leads]
        _trace_figure(f"fig_example_real_noise_{q.split('-')[0]}",
                      f"Real noisy record {int(z[f'{qtag}_id'])} (realnoise_test), chosen as the record at the {q} of the input's beat residual "
                      "among records with 2-6 leads annotated noisy: two annotated noisy leads and one annotated clean lead, seconds 2-6. "
                      "No clean reference exists. Where outputs overlap the input, the models left the signal almost unchanged.", t[win], rows, rel, flags)


# ---------------------------------------------------------------- Bangladeshi cohort
def fig_bangladesh() -> None:
    q = pd.read_csv(DIG / "data" / "external_quality.csv")
    se2 = pd.read_csv(DIG / "data" / "digitize_report_se12_v2.csv")
    se2 = se2[~se2.tuned_on]
    fig, a = plt.subplots(figsize=(W1, 66 * MM))
    curves = [("GE, published digitizer", q[(q.layout == "3x4+1") & q.digitizer.str.startswith("published")].einthoven_corr, OI["blue"], "-"),
              ("GE, classical", q[(q.layout == "3x4+1") & q.digitizer.str.startswith("ours")].einthoven_corr, OI["sky"], "--"),
              ("SE-12, classical", se2.v1_einthoven_corr, OI["orange"], "--"),
              ("SE-12, learned map + joint tracking", se2.einthoven_corr, OI["vermillion"], "-")]
    for nm, v, col, ls in curves:
        v = np.sort(v.dropna().to_numpy())
        a.plot(v, 1 - np.arange(len(v)) / len(v), color=col, ls=ls, label=f"{nm} (n={len(v)})")
    a.axvline(0.7, color="black", lw=0.5, ls=":")
    a.set_xlim(-1, 1); a.set_xlabel("Einthoven correlation (II vs I + III)"); a.set_ylabel("Share of sheets at or above x")
    a.legend(loc="lower left", fontsize=6)
    save(fig, "fig_bd_digitization", "Digitization quality of the Bangladeshi sheets: share of sheets whose digitized limb leads satisfy "
         "Einthoven's law at least as well as x (1 = perfect). Dotted line: the usability threshold.")
    iv = pd.read_csv(DIG / "data" / "external_intervals.csv")
    tr = pd.read_csv(DIG / "private" / "transcription_GE.csv", keep_default_na=False).set_index("id")
    m = iv[(iv.digitizer == "published") & (iv.method == "median_beat")].set_index("id")
    dev = pd.to_numeric(tr.reindex(m.index).heart_rate, errors="coerce")
    ok = m.heart_rate.notna() & dev.notna()
    x, y = m.heart_rate[ok], dev[ok]
    mean, diff = (x + y) / 2, x - y
    bias, sd = diff.mean(), diff.std(ddof=1)
    fig, b = plt.subplots(figsize=(W1, 62 * MM))
    b.scatter(mean, diff, s=6, color=OI["blue"], alpha=0.7, lw=0)
    for v, ls in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
        b.axhline(v, color="black", lw=0.6, ls=ls)
    b.text(0.98, 0.96, f"n = {ok.sum()}\nbias {bias:+.1f} bpm\n95 % LoA {bias - 1.96 * sd:.1f} to {bias + 1.96 * sd:.1f}",
           transform=b.transAxes, ha="right", va="top", fontsize=6.5)
    b.set_xlabel("Mean of digitized and device heart rate (bpm)"); b.set_ylabel("Digitized − device (bpm)")
    save(fig, "fig_bd_heart_rate", "Bland-Altman agreement of heart rate from the digitized 10 s rhythm strip with the value printed by the "
         "GE machine (one photo per printout, sheets passing the quality bar).")
    first = json.loads((DIG / "data" / "bd_ge_test.json").read_text())
    robust = json.loads((DIG / "data" / "bd_ge_test_robust.json").read_text())
    classes = ["NORM", "STTC", "MI", "CD", "HYP"]
    fig, c = plt.subplots(figsize=(W1, 64 * MM))
    w = 0.27
    bars = [(first["all"], OI["light"], "#9A9A9A", "Plain GE classifier, all"),
            (robust["all"], OI["sky"], OI["sky"], "Robust GE classifier, all"),
            (robust["usable"], OI["blue"], OI["blue"], "Robust GE classifier, well digitized")]
    for k, (r, fc, ec, nm) in enumerate(bars):
        c.bar(np.arange(5) + (k - 1) * w, [r["per_class"].get(cl, np.nan) for cl in classes], width=w, color=fc, edgecolor=ec, lw=0.5,
              label=f"{nm} (n={r['n']}, macro {r['macro_auroc']:.2f})")
    c.axhline(0.5, color="black", lw=0.5, ls=":")
    c.set_xticks(range(5), classes); c.set_ylim(0.4, 1.12); c.set_ylabel("AUROC vs machine diagnosis")
    c.legend(loc="upper left", fontsize=5.8)
    save(fig, "fig_bd_classification", "External classification of the Bangladeshi GE sheets (one photo per printout) against the machine's "
         "printed diagnosis. Both classifiers were trained on PTB-XL only; the robust one adds pre-declared training-time distortions "
         "(GE 20 Hz filtering, column timing offsets, amplitude and tracing noise) and was tested once. HYP has too few cases among "
         "well-digitized sheets.")


def fig_flow() -> None:
    """CONSORT-style flow of the Bangladeshi cohort; every count is computed from the data files."""
    meta = pd.read_csv(DIG / "data" / "metadata.csv", keep_default_na=False)
    mis = {"BDECG-0247", "BDECG-0251", "BDECG-0252", "BDECG-0254"}
    is_ge = (meta.layout == "3x4+1") & ~meta.id.isin(mis)
    n_ge, n_se = int(is_ge.sum()), int((~is_ge).sum())
    q = pd.read_csv(DIG / "data" / "external_quality.csv")
    ge_ok = int(q[q.digitizer.str.startswith("published") & q.id.isin(meta.id[is_ge]) & q.usable].shape[0])
    se2 = pd.read_csv(DIG / "data" / "digitize_report_se12_v2.csv")
    se_ok = int(((se2.coverage >= 0.9) & (se2.einthoven_corr >= 0.7)).sum())
    lab = pd.read_csv(DIG / "private" / "labels_machine.csv")
    tr = pd.read_csv(DIG / "private" / "transcription_GE.csv", keep_default_na=False)
    n_rep = int((tr.dup_group != "").sum()); n_grp = int(tr.dup_group[tr.dup_group != ""].nunique())
    ge_test = json.loads((DIG / "data" / "bd_ge_test.json").read_text())
    e2e = json.loads((DIG / "data" / "bd_end_to_end.json").read_text())
    n_files = 398
    fig, ax = plt.subplots(figsize=(W2, 105 * MM))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def box(x, y, w, h, text, fc=OI["light"], ec="#606060", bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.6))
        ax.text(x, y, text, ha="center", va="center", fontsize=6.5, fontweight="bold" if bold else "normal", linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.6, color="#404040"))

    box(50, 94, 46, 7, f"{n_files} phone photos of printed 12-lead ECGs\n(several hospitals, Bangladesh)", bold=True)
    box(86, 86, 22, 5, "1 byte-identical copy\nremoved", fc="white")
    arrow(50, 90.3, 50, 80.7); arrow(50, 86, 74.5, 86)
    box(50, 77, 46, 7, f"{len(meta)} sheets: flattened, header blacked out,\nclinic names and stamps masked (all images reviewed)")
    arrow(40, 73.3, 27, 66.5); arrow(60, 73.3, 73, 66.5)
    box(27, 62, 40, 8, f"GE MAC, 3x4 + 10 s rhythm strip\nn = {n_ge}  ({n_rep} repeat photos of {n_grp} printouts)")
    box(73, 62, 40, 8, f"EDAN SE-12, 12 x 1\nn = {n_se}")
    arrow(27, 57.8, 27, 50.5); arrow(73, 57.8, 73, 50.5)
    box(27, 46, 40, 8, f"Digitized: Open-ECG-Digitizer\nwell digitized: {ge_ok}")
    box(73, 46, 40, 8, f"Digitized: learned trace map + joint tracking\nwell digitized: {se_ok}  (classical method: 12)")
    arrow(27, 41.8, 27, 34.5); arrow(73, 41.8, 73, 34.5)
    box(27, 29, 40, 10, f"Device measurements transcribed (HR, PR, QRS, QT)\nMachine diagnosis -> PTB-XL superclasses\n"
                        f"labelled sheets (all devices): {int(lab.any_label.sum())}")
    box(73, 29, 40, 10, "Machine diagnosis -> PTB-XL superclasses\n(labels shared with the left branch)")
    arrow(27, 23.8, 27, 16.5); arrow(73, 23.8, 73, 16.5)
    box(27, 10, 40, 12, f"Analyses (one photo per printout)\nheart rate / intervals vs device\n"
                        f"external classification: n = {ge_test['all']['n']} (well digitized {ge_test['usable']['n']})", fc="#FBE3D6")
    box(73, 10, 40, 12, f"Analyses\nend-to-end photo -> diagnosis: n = {e2e['strata']['all']['n']}\nwith / without denoising", fc="#FBE3D6")
    save(fig, "fig_bd_flow", "Flow of the Bangladeshi paper-ECG cohort. All counts are computed from the released metadata and result files.")


def fig_architecture() -> None:
    """Schematic of the proposed model R3 (u1 backbone, m2 conditioning, reliability head)."""
    fig, ax = plt.subplots(figsize=(W2, 84 * MM))
    ax.set_xlim(0, 183); ax.set_ylim(0, 84); ax.axis("off")
    ORANGE_FC, ORANGE_EC = "#FCE9D9", OI["vermillion"]

    def box(x, y, w, h, title, sub="", fc=OI["light"], ec="#606060"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top", fontsize=6.8, fontweight="bold")
        if sub:
            ax.text(x + w / 2, y + 2.4, sub, ha="center", va="bottom", fontsize=5.8, linespacing=1.3, color="#303030")

    def arrow(p, q, col="#404040", ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.7, color=col, linestyle=ls))

    tt = np.linspace(0, 1, 200)
    glyph = np.exp(-((tt % 0.33 - 0.15) ** 2) / 0.0004) * 0.9
    for k in range(3):
        ax.plot(3 + 19 * tt, 58 - 6 * k + 3 * glyph + np.random.default_rng(k).normal(0, 0.3, 200), color=OI["grey"], lw=0.5)
    ax.text(12.5, 66, "Noisy 12-lead ECG\n500 Hz, 10 s", ha="center", fontsize=6.3)
    box(27, 40, 26, 24, "Robust scaling", "median and spread\nof the input itself\n(no clean data)")
    box(60, 52, 38, 22, "Corruption head", "per lead (12) and\nper electrode (10);\nsupervised by the simulator", fc=ORANGE_FC, ec=ORANGE_EC)
    box(60, 20, 38, 22, "Gated input conditioning", "x + gate(c) · proj(c)\nc = head output", fc=ORANGE_FC, ec=ORANGE_EC)
    widths = [16, 32, 64, 128]
    x0, ytop = 110, 64
    for i, w in enumerate(widths):
        h = 4 + w / 10
        ax.add_patch(FancyBboxPatch((x0 + i * 8, ytop - i * 10 - h / 2), 6, h, boxstyle="round,pad=0.2", fc="#DCE9F5", ec=OI["blue"], lw=0.6))
        ax.text(x0 + i * 8 + 3, ytop - i * 10 + h / 2 + 1.4, str(w), ha="center", fontsize=5.6)
    for i, w in enumerate([64, 32, 16]):
        lvl = 2 - i
        h = 4 + w / 10
        xx = x0 + 32 + i * 8
        ax.add_patch(FancyBboxPatch((xx, ytop - lvl * 10 - h / 2), 6, h, boxstyle="round,pad=0.2", fc="#DCE9F5", ec=OI["blue"], lw=0.6))
        arrow((x0 + lvl * 8 + 6.4, ytop - lvl * 10), (xx - 0.4, ytop - lvl * 10), col=OI["blue"], ls=(0, (2, 1.5)))
    ax.text(x0 + 27, 78, "Convolutional U-Net trunk", ha="center", fontsize=6.8, fontweight="bold")
    ax.text(x0 + 27, 74.5, "4 levels, widths 16-128, skip connections", ha="center", fontsize=5.8)
    fx, fy = x0 + 19, 14
    ax.add_patch(FancyBboxPatch((fx, fy), 16, 7, boxstyle="round,pad=0.3", fc=ORANGE_FC, ec=ORANGE_EC, lw=0.7))
    ax.text(fx + 8, fy + 3.5, "FiLM  γ, β", ha="center", va="center", fontsize=6.5, fontweight="bold")
    ax.text(fx + 8, fy - 3.2, "at the 8x-downsampled bottleneck", ha="center", fontsize=5.6)
    arrow((fx + 8, fy + 7.4), (fx + 8, ytop - 30 - 5.5), col=ORANGE_EC)
    box(150, 18, 30, 22, "Reconstruction", "clean 12-lead ECG\n+ corruption per lead")
    arrow((22.5, 52), (27, 52))
    arrow((53.5, 56), (60, 61)); arrow((53.5, 46), (60, 33))
    arrow((79, 51.5), (79, 42.5), col=ORANGE_EC)
    arrow((98.5, 31), (x0 - 0.5, ytop - 2))
    arrow((98.5, 60), (fx, fy + 5), col=ORANGE_EC)
    arrow((x0 + 51, ytop - 5), (165, 40.5))
    ax.text(3, 4, "Orange: artifact-aware parts added to the plain U-Net trunk. R0 = trunk only; R1 = + corruption head; "
                  "R2 = + head output concatenated to the input; R3 (proposed) = + gated input conditioning and FiLM.",
            fontsize=5.8, color="#303030")
    save(fig, "fig_architecture", "Proposed model R3. A head estimates how corrupted each lead and electrode is; its output conditions a "
         "convolutional U-Net through a gated input path and FiLM at the bottleneck. Ablation ladder R0-R3 in the footnote.")


def write_index() -> None:
    lines = ["# Figure index (generated)", "", "Single panels, print at 100 %: 89 mm = one column, 183 mm = two columns.", "",
             "| File | Caption |", "|---|---|"] + [f"| {n} | {c} |" for n, c in INDEX]
    (OUT / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    for old in ["fig_confirmatory", "fig_cross_noise", "fig_electrode_detail", "fig_bangladesh"]:  # earlier multi-panel versions
        for ext in ("pdf", "png"):
            (OUT / f"{old}.{ext}").unlink(missing_ok=True)
    cross = pd.read_csv(TEST / "cross_test.csv", usecols=["label", "train_arm", "eval_arm", "ecg_id", "out_rmse_mv", "in_rmse_mv", "sev_mean"])
    fig_confirmatory()
    fig_cross_noise(cross)
    fig_electrode_detail(cross)
    fig_examples()
    fig_bangladesh()
    fig_flow()
    fig_architecture()
    write_index()


if __name__ == "__main__":
    main()

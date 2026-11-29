"""Result figures: hypothesis estimates, electrode-level detail, example record, cross-noise matrix and ablation ladder.

The hypothesis estimates in fig_confirm are transcribed from the reports of analyze_extra.py and analyze_downstream.py; every
other value is computed here from the files in results/.
Run:  python scripts/figures/plots.py
"""
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

from common import DATA, FULL, HALF, LEADS, MM, OI, RESULTS, TEST, panel, plt, save

U = "−"
COL = {"Noisy input": OI["grey"], "CBAM-DAE": OI["green"], "U-Net": OI["sky"], "Base U-Net": OI["orange"],
       "CAG-UNet": OI["vermillion"]}


def fig_confirm():
    # (label, estimate, low, high, confirmatory and supported); H1 in microvolts
    h1 = [("H1a  CAG-UNet " + U + " Base U-Net", -0.94, -1.11, -0.76, True), ("H1b  CAG-UNet " + U + " U-Net", -2.06, -2.30, -1.82, True)]
    h2 = [("H2a  U-Net (electrode)", -0.0448, -0.0529, -0.0373, True), ("H2b  CBAM-DAE (electrode)", -0.0183, -0.0217, -0.0151, True),
          ("H2c  U-Net (dipole)", -0.0036, -0.0058, -0.0019, False)]
    h3 = [("H3  CAG-UNet", 0.784, 0.759, 0.809, True)]
    h4 = [("H4a  vs input, electrode", 0.0147, 0.0101, 0.0192, True), ("H4b  vs input, real noise", 0.0017, -0.0009, 0.0045, False),
          ("H4c-i  vs Base U-Net, electrode", 0.0004, -0.0008, 0.0017, False), ("H4c-ii  vs U-Net, electrode", 0.0004, -0.0015, 0.0022, False)]
    H = 97
    fig = plt.figure(figsize=(FULL, H * MM))

    def ax_mm(x, y, w, h):
        return fig.add_axes([x / 190, y / H, w / 190, h / H])

    specs = [("a", ax_mm(45, 56, 45, 30), h1, 0.0, "Per-record RMSE difference (µV)", (-2.5, 0.15)),
             ("b", ax_mm(138, 56, 48, 30), h2, 0.0, "Beat residual ratio difference\n(vs additive training)", (-0.056, 0.002)),
             ("c", ax_mm(45, 13, 45, 28), h3, 0.5, "Within-record AUROC", (0.48, 0.83)),
             ("d", ax_mm(138, 13, 48, 28), h4, 0.0, "Classifier macro AUROC difference\n(CAG-UNet " + U + " comparator)", (-0.003, 0.021))]
    for letter, ax, rows, null, xlabel, xlim in specs:
        y = np.arange(len(rows))[::-1]
        for yi, (_n, est, lo, hi, ok) in zip(y, rows):
            col = OI["vermillion"] if ok else OI["grey"]
            ax.plot([lo, hi], [yi, yi], color=col, lw=1.8, solid_capstyle="round")
            ax.plot(est, yi, "o", color=col, ms=4.5, mec="white", mew=0.6)
        ax.axvline(null, color="black", lw=0.7, ls=(0, (3, 2)))
        ax.set_yticks(y, [r[0] for r in rows]); ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    for letter, ax, *_ in specs:
        x = 3 if letter in "ac" else 96
        top = ax.get_position().y1
        fig.text(x / 190, top + 1.5 / H, f"({letter})", fontsize=10, fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=c, marker="o", lw=1.8, ms=4.5, label=t) for c, t in
                        ((OI["vermillion"], "confirmatory hypothesis, supported"), (OI["grey"], "estimation only"))],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    save(fig, "confirm")


def fig_detail(cross):
    d = cross[(cross.eval_arm == "electrode") & (cross.train_arm == "electrode") & cross.label.isin(["m2_rel", "m0", "unet12", "cbam_dae"])]
    per = d.groupby(["label", "ecg_id"])[["out_rmse_mv", "in_rmse_mv", "sev_mean"]].mean().reset_index()
    inp = per.groupby("ecg_id")[["in_rmse_mv", "sev_mean"]].first().reset_index()
    names = {"cbam_dae": "CBAM-DAE", "unet12": "U-Net", "m0": "Base U-Net", "m2_rel": "CAG-UNet"}
    vals = {"Noisy input": inp.in_rmse_mv.to_numpy() * 1000}
    for lab, nm in names.items():
        vals[nm] = per[per.label == lab].out_rmse_mv.to_numpy() * 1000
    order = list(vals)
    H = 82
    fig = plt.figure(figsize=(FULL, H * MM))
    a = fig.add_axes([17 / 190, 14 / H, 80 / 190, 61 / H])
    b = fig.add_axes([116 / 190, 14 / H, 71 / 190, 61 / H])
    pos = np.arange(len(order))
    parts = a.violinplot([np.log10(vals[k]) for k in order], positions=pos, widths=0.82, showextrema=False)
    for body, k in zip(parts["bodies"], order):
        body.set_facecolor(COL[k]); body.set_edgecolor("none"); body.set_alpha(0.65)
    for p, k in zip(pos, order):
        v = np.log10(vals[k]); q1, med, q3 = np.percentile(v, [25, 50, 75])
        a.plot([p, p], [q1, q3], color="black", lw=2.0, solid_capstyle="butt")
        a.plot(p, med, "o", color="white", ms=3.4, mec="black", mew=0.6)
        a.text(p, v.max() + 0.05, f"{np.mean(vals[k]):.1f}", ha="center", fontsize=7.5)
    a.set_xticks(pos, ["Noisy\ninput", "CBAM-\nDAE", "U-Net", "Base\nU-Net", "CAG-\nUNet"])
    lo = min(np.log10(v.min()) for v in vals.values()); hi = max(np.log10(v.max()) for v in vals.values())
    ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if lo - 0.05 <= np.log10(t) <= hi + 0.15]
    a.set_yticks(np.log10(ticks), [f"{t:g}" for t in ticks]); a.set_ylim(lo - 0.08, hi + 0.2)
    a.set_ylabel("Per-record RMSE (µV, log scale)")
    bins = np.quantile(inp.sev_mean, np.linspace(0, 1, 9))
    inset = b.inset_axes([0.46, 0.47, 0.52, 0.27])
    for nm, lab in [("U-Net", "unet12"), ("Base U-Net", "m0"), ("CAG-UNet", "m2_rel")]:
        g = per[per.label == lab]
        idx = np.clip(np.digitize(g.sev_mean, bins[1:-1]), 0, 7)
        ratio = [g.out_rmse_mv[idx == i].mean() / g.in_rmse_mv[idx == i].mean() for i in range(8)]
        centres = [np.median(g.sev_mean[idx == i]) for i in range(8)]
        b.plot(centres, ratio, "-o", color=COL[nm], lw=0.9, ms=2.6, label=nm)
        inset.plot(centres[-3:], ratio[-3:], "-o", color=COL[nm], lw=0.9, ms=2.8)
    b.axhline(1, color="black", lw=0.6, ls=":")
    b.set_ylim(0.2, 2.45)
    b.set_xlabel("Simulated artifact severity (mean over leads)"); b.set_ylabel("RMSE / RMSE of noisy input")
    b.legend(loc="upper right")
    inset.set_title("three most severe octiles", fontsize=7.5, pad=2)
    inset.tick_params(labelsize=7, length=2)
    inset.set_yticks([0.40, 0.45, 0.50], ["0.40", "0.45", "0.50"])
    for s in ("top", "right"):
        inset.spines[s].set_visible(True)
    for letter, x in (("a", 2), ("b", 101)):
        fig.text(x / 190, 76.5 / H, f"({letter})", fontsize=10, fontweight="bold")
    save(fig, "detail")


def fig_cross(cross):
    arms, test_arms = ["baseline", "dipole", "electrode", "mixed"], ["baseline", "dipole", "electrode"]
    names = {"baseline": "Additive", "dipole": "Dipole", "electrode": "Electrode", "mixed": "Mixed"}
    # diverging, colour-blind safe, white at 1.0 (no change)
    cmap = LinearSegmentedColormap.from_list("div", ["#08519C", "#6BAED6", "#F7F7F7", "#F4A261", "#B2400A"])
    norm = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=1.6)
    H = 76
    fig = plt.figure(figsize=(FULL, H * MM))
    for k, (label, title) in enumerate((("unet12", "U-Net"), ("m2_rel", "CAG-UNet"))):
        ax = fig.add_axes([(19 + k * 71) / 190, 13 / H, 64 / 190, 54 / H])
        d = cross[cross.label == label]
        mat = np.full((4, 3), np.nan)
        for i, tr in enumerate(arms):
            for j, ev in enumerate(test_arms):
                g = d[(d.train_arm == tr) & (d.eval_arm == ev)]
                if len(g):
                    per = g.groupby("ecg_id")[["out_rmse_mv", "in_rmse_mv"]].mean()
                    mat[i, j] = per.out_rmse_mv.mean() / per.in_rmse_mv.mean()
        im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
        for i in range(4):
            for j in range(3):
                v = mat[i, j]
                ax.text(j, i, "not trained" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="#555555" if np.isnan(v) else ("white" if (v < 0.35 or v > 1.35) else "black"))
        ax.set_xticks(range(3), [names[a] for a in test_arms]); ax.set_yticks(range(4), [names[a] for a in arms] if k == 0 else [""] * 4)
        ax.set_xticks(np.arange(-0.5, 3), minor=True); ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.grid(which="minor", color="#C8C8C8", lw=0.5); ax.tick_params(which="both", length=0)
        ax.set_xlabel("Test noise")
        if k == 0:
            ax.set_ylabel("Training noise")
        for s in ax.spines.values():
            s.set_visible(False)
        fig.text((19 + k * 71 + 32) / 190, 69.5 / H, f"({'ab'[k]}) {title}", fontsize=9.5, fontweight="bold", ha="center")
    cax = fig.add_axes([161 / 190, 13 / H, 3.5 / 190, 54 / H])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0, 1.2, 1.4, 1.6], labels=["0", "0.25", "0.5", "0.75", "1.0\n(no change)", "1.2", "1.4", "1.6"])
    cb.set_label("RMSE / RMSE of noisy input", labelpad=9); cb.outline.set_linewidth(0.5)
    cax.axhline(1.0, color="black", lw=1.2)
    save(fig, "cross")


def fig_example():
    z = np.load(DATA / "examples_data.npz")
    t = np.arange(5000) / 500
    win, zoom = (t >= 2) & (t < 6), (t >= 2.5) & (t < 3.1)
    leads = ["II", "III", "aVF"]
    H = 108
    fig = plt.figure(figsize=(FULL, H * MM))
    styles = [("Noisy input", "noisy", "#A6A6A6", 1.1, 1.1), ("Clean reference", "clean", "black", 1.0, 1.1),
              ("U-Net", "unet", OI["blue"], 0.8, 0.9), ("CAG-UNet (proposed)", "r3", OI["vermillion"], 0.8, 0.9)]
    for k, lead in enumerate(leads):
        j = LEADS.index(lead)
        y0 = 74 - k * 31
        ax = fig.add_axes([13 / 190, y0 / H, 122 / 190, 22 / H])
        zx = fig.add_axes([148 / 190, y0 / H, 40 / 190, 22 / H])
        for name, key, col, lw, zlw in styles:
            v = z[f"el90_{key}"][:, j]
            ax.plot(t[win], v[win], color=col, lw=lw, label=name)
            if key != "noisy":
                zx.plot(t[zoom], v[zoom], color=col, lw=zlw, ls=(0, (4, 1.2)) if key == "unet" else "-")
        ax.axvspan(2.5, 3.1, color="#F2E3A0", alpha=0.45, lw=0, zorder=0)
        ax.set_xlim(2, 6); ax.set_ylim(-1.5, 1.6); ax.set_ylabel("mV", labelpad=1)
        fig.text(13 / 190, (y0 + 23.2) / H, f"Lead {lead}    estimated corruption {float(np.mean(z['el90_rel'][:, j])):.2f}",
                 fontsize=8, fontweight="bold")
        zx.set_xlim(2.5, 3.1); zx.set_xticks([2.6, 2.8, 3.0]); zx.tick_params(labelsize=7.5)
        for s in ("top", "right"):
            zx.spines[s].set_visible(True)
        fig.text(148 / 190, (y0 + 23.2) / H, f"zoom, lead {lead} (without input)", fontsize=8)
        if k < 2:
            ax.tick_params(axis="x", labelbottom=False)
            zx.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Time (s)"); zx.set_xlabel("Time (s)")
        if k == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.22), ncol=4, borderaxespad=0.0, handlelength=1.8)
    save(fig, "example")


def fig_ladder():
    c = pd.read_csv(TEST / "cross_test.csv.gz", usecols=["label", "checkpoint", "train_arm", "eval_arm", "ecg_id", "out_rmse_mv"])
    extra = [pd.read_csv(RESULTS / "ladder" / f"ladder_s{s}_cross_test.csv.gz") for s in (1, 2)]
    c = pd.concat([c] + [e[c.columns] for e in extra], ignore_index=True)
    rungs = [("m0", "Base\nU-Net", "#555555"), ("m0_rel", "Multi-task\nU-Net", OI["sky"]),
             ("m1_rel", "Concat-cond.\nU-Net", OI["purple"]), ("m2_rel", "CAG-UNet", OI["vermillion"])]
    c = c[(c.train_arm == "electrode") & (c.eval_arm == "electrode") & c.label.isin([r[0] for r in rungs])]
    c = c.assign(seed=c.checkpoint.str.extract(r"_s(\d)$")[0].astype(int))
    seeds = c.groupby(["label", "seed"]).out_rmse_mv.mean().mul(1000).unstack()
    H = 76
    fig = plt.figure(figsize=(HALF, H * MM))
    ax = fig.add_axes([12 / 90, 11 / H, 76 / 90, 52 / H])
    for i, (lab, _name, col) in enumerate(rungs):
        v = seeds.loc[lab]
        ax.plot([i - 0.36, i + 0.36], [v.mean()] * 2, color="black", lw=2.0, solid_capstyle="butt", zorder=2)
        ax.text(i, 20.2, f"{v.mean():.2f}", ha="center", fontsize=7.5)
        for s, val in v.items():
            x = i + (s - 1) * 0.25
            posthoc = lab in ("m0_rel", "m1_rel") and s > 0
            ax.plot(x, val, "o", ms=5, mew=1.1, mec=col, mfc="white" if posthoc else col, zorder=3)
            below = val < v.mean() - 0.05
            ax.text(x, val - 0.19 if below else val + 0.17, f"s{s}", ha="center", va="top" if below else "baseline", fontsize=7)
    ax.set_xticks(range(4), [r[1] for r in rungs]); ax.set_xlim(-0.5, 3.5); ax.set_ylim(20, 26)
    ax.set_ylabel("Mean per-record RMSE (µV)")
    fig.legend(handles=[Line2D([], [], ls="", marker="o", mec="black", mfc="black", ms=5, label="pre-planned seed"),
                        Line2D([], [], ls="", marker="o", mec="black", mfc="white", ms=5, label="post hoc seed"),
                        Line2D([], [], color="black", lw=2.0, label="mean of seeds (value below)")],
               loc="upper center", ncol=2, fontsize=7.2, handlelength=1.4, columnspacing=1.0)
    print(seeds.round(2).assign(mean=seeds.mean(1).round(2)))
    save(fig, "ladder")


if __name__ == "__main__":
    cross = pd.read_csv(TEST / "cross_test.csv.gz", usecols=["label", "train_arm", "eval_arm", "ecg_id", "out_rmse_mv", "in_rmse_mv", "sev_mean"])
    fig_confirm()
    fig_detail(cross)
    fig_cross(cross)
    fig_example()
    fig_ladder()

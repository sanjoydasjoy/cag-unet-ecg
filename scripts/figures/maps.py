"""Lead-off figure (one detached electrode: circuit, lead-matrix column, leads) and the corruption estimate on a real record.

Inputs: results/figure_data/leadoff_example.npz (make_leadoff_example.py) and examples_data.npz (make_examples.py).
Run:  python scripts/figures/maps.py
"""
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

from common import DATA, FULL, LEADS, MM, OI, plt, save
from cagunet.corruption_electrode.engine import lead_matrix
from cagunet.corruption_electrode.severity import reference_amplitude, severity_map

INK, FS = "#14181D", 500


def canvas(top, bottom=0.0):
    """One axes covering a 190 mm wide figure, in millimetre coordinates from y = bottom to y = top."""
    fig = plt.figure(figsize=(FULL, (top - bottom) * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 190); ax.set_ylim(bottom, top); ax.axis("off")
    return fig, ax


def colored_line(ax, x, y, c, cmap, vmin, vmax, lw):
    pts = np.column_stack([x, y]).reshape(-1, 1, 2)
    lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap=cmap, norm=plt.Normalize(vmin, vmax),
                        linewidths=lw, capstyle="round")
    lc.set_array(c[:-1])
    ax.add_collection(lc)


def scale_bar(ax, x, y, w_mm, h_mm, tlabel, vlabel):
    ax.plot([x, x, x + w_mm], [y + h_mm, y, y], color=INK, lw=1.0, solid_capstyle="butt", solid_joinstyle="miter")
    ax.text(x + w_mm / 2, y - 0.8, tlabel, ha="center", va="top", fontsize=7.5)
    ax.text(x - 0.8, y + h_mm / 2, vlabel, ha="right", va="center", fontsize=7.5)


def wire(ax, pts, **kw):
    x, y = zip(*pts)
    ax.plot(x, y, color=kw.pop("color", INK), lw=kw.pop("lw", 0.9), solid_capstyle="round", solid_joinstyle="round", zorder=1, **kw)


def resistor(ax, p, q, label_side):
    """IEC resistor box in the middle of the wire p-q, labelled R on the given side (+1 or -1 of the normal)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    u = (q - p) / np.linalg.norm(q - p)
    n = np.array([-u[1], u[0]])
    mid = (p + q) / 2
    a, b = mid - 4.2 * u, mid + 4.2 * u
    wire(ax, [p, a]); wire(ax, [b, q])
    ax.add_patch(Polygon([a + 1.5 * n, b + 1.5 * n, b - 1.5 * n, a - 1.5 * n], closed=True, fc="white", ec=INK, lw=0.9, zorder=2))
    ax.text(*(mid + label_side * 4.2 * n), "$R$", ha="center", va="center", fontsize=8)


def node(ax, xy, name, fault=False):
    ax.add_patch(Circle(xy, 4.0, fc=OI["vermillion"] if fault else "#E3E6EA", ec=INK, lw=0.9, zorder=3))
    ax.text(*xy, name, ha="center", va="center", fontsize=8, fontweight="bold", color="white" if fault else INK, zorder=4)


def circuit(ax):
    """Limb electrodes joined through equal resistors to the Wilson central terminal; LA contact open."""
    ra, la, ll, wct = (9.0, 86.0), (51.0, 86.0), (30.0, 40.0), (30.0, 69.0)
    resistor(ax, ra, wct, -1)
    resistor(ax, la, wct, 1)
    resistor(ax, ll, wct, 1)
    ax.add_patch(Circle(wct, 1.3, fc=INK, ec=INK, zorder=3))
    ax.text(wct[0], wct[1] + 5.2, "WCT", ha="center", va="center", fontsize=8, fontweight="bold")
    node(ax, ra, "RA"); node(ax, la, "LA", fault=True); node(ax, ll, "LL")
    # skin contacts: closed for RA and LL, open for LA
    for (x, y), d in ((ra, 1), (ll, -1)):
        wire(ax, [(x, y + 4.0 * d), (x, y + 10.0 * d)])
        ax.plot([x - 3.2, x + 3.2], [y + 10.0 * d] * 2, color=INK, lw=2.2, solid_capstyle="butt")
    x, y = la
    wire(ax, [(x, y + 4.0), (x, y + 6.5)], color=OI["vermillion"])
    wire(ax, [(x, y + 6.5), (x + 4.6, y + 11.0)], color=OI["vermillion"], lw=1.4)      # open switch
    for yy in (y + 6.5, y + 12.2):
        ax.add_patch(Circle((x, yy), 0.8, fc="white", ec=OI["vermillion"], lw=1.0, zorder=3))
    wire(ax, [(x, y + 13.0), (x, y + 15.0)], color=OI["vermillion"])
    ax.plot([x - 3.2, x + 3.2], [y + 15.0] * 2, color=OI["vermillion"], lw=2.2, solid_capstyle="butt")
    ax.text(x - 5.0, y + 23.0, "LA detached: floating\npotential $f_{\\mathrm{LA}}(t)$", ha="center", va="center", fontsize=8,
            color=OI["vermillion"], fontweight="bold", linespacing=1.3)
    ax.text(ra[0], ra[1] + 13.5, "skin", ha="center", va="center", fontsize=7.5)
    # reference bus to the precordial leads
    wire(ax, [wct, (53.0, wct[1]), (53.0, 20.0)])
    ax.add_patch(FancyArrowPatch((53.0, 22.0), (53.0, 18.6), arrowstyle="-|>", mutation_scale=8, color=INK, lw=0.9))
    ax.add_patch(FancyBboxPatch((7.0, 8.0), 52.0, 10.4, boxstyle="round,pad=0,rounding_size=1.5", fc="#F2F4F6", ec=INK, lw=0.8))
    ax.text(33.0, 13.2, "precordial leads\n$V_i = e_{\\mathrm{V}i} - \\mathrm{WCT}$   ($i = 1, \\ldots, 6$)", ha="center", va="center", fontsize=8, linespacing=1.35)
    ax.text(30.0, 1.0, "WCT = $(e_{\\mathrm{RA}}+e_{\\mathrm{LA}}+e_{\\mathrm{LL}})\\,/\\,3$", ha="center", va="center", fontsize=8.5)


def fig_physics():
    d = np.load(DATA / "leadoff_example.npz")
    clean, y = d["clean"].astype(float), d["leadoff_y"].astype(float)
    # lead severity as the paper defines it: from the device-filtered difference (both signals are stored filtered)
    sev = severity_map(y - clean, reference_amplitude(clean, 0.02), FS)
    column = np.asarray(lead_matrix(True))[:, 1]                                   # LA column of the simulator's matrix
    w = slice(0, 4 * FS)
    change = 1000 * np.sqrt(np.mean((y - clean)[w] ** 2, axis=0))                  # RMS change over the window shown, uV
    unit = change[np.abs(column) == 1].mean()
    assert np.allclose(change, np.abs(column) * unit, rtol=0.01, atol=0.5), (column, change)
    cmap = LinearSegmentedColormap.from_list("sev", ["#7C8792", "#F4A261", OI["vermillion"], "#7A0C02"])
    fig, ax = canvas(124, -9)
    circuit(ax)
    # (b) the LA column, aligned with the leads
    rows = [104.0 - 8.5 * i - (2.5 if i >= 6 else 0.0) for i in range(12)]
    style = {1.0: ("+1", "#A04700", "white"), -1.0: ("\u22121", "#00507D", "white"), -0.5: ("\u22121/2", "#A2D6F3", INK),
             -1 / 3: ("\u22121/3", "#D0EAF9", INK), 0.0: ("0", "#1F8A66", "white")}
    for i, yy in enumerate(rows):
        key = min(style, key=lambda k: abs(k - column[i]))
        text, fc, tc = style[key]
        zero = abs(column[i]) < 1e-9
        ax.text(80.0, yy, LEADS[i], ha="right", va="center", fontsize=8.5, fontweight="bold", color="#00785A" if zero else INK)
        ax.add_patch(plt.Rectangle((82.0, yy - 3.6), 13.0, 7.2, fc=fc, ec="white", lw=0.8))
        ax.text(88.5, yy, text, ha="center", va="center", fontsize=8.5, color=tc, fontweight="bold" if zero else "normal")
    for lo, hi, label in ((5, 0, "limb leads"), (11, 6, "precordial (via WCT)")):
        ya, yb = rows[lo] - 3.6, rows[hi] + 3.6
        ax.plot([71.0, 69.5, 69.5, 71.0], [yb, yb, ya, ya], color=INK, lw=0.8)
        ax.text(66.8, (ya + yb) / 2, label, rotation=90, ha="center", va="center", fontsize=7.8)
    # (c) clean and detached traces
    t = np.arange(4 * FS) / FS
    x0, x1, mv = 99.0, 171.0, 5.2
    xs = x0 + t / 4.0 * (x1 - x0)
    for i, yy in enumerate(rows):
        ax.plot(xs, yy + mv * clean[w, i], color="#BFC5CC", lw=1.6, zorder=1)
        colored_line(ax, xs, yy + mv * np.clip(y[w, i], -1.6, 1.6), sev[w, i], cmap, 0, 1, 0.85)
        ax.text(181.0, yy, f"{change[i]:.0f}", ha="center", va="center", fontsize=8,
                color="#00785A" if change[i] < 0.5 else INK, fontweight="bold" if change[i] < 0.5 else "normal")
    top = 116.5                                             # common baseline of the panel letters and first title lines
    for letter, x, title in (("a", 2.0, "Electrodes and Wilson terminal"), ("b", 66.0, "LA column"),
                             ("c", 99.0, "12 leads: clean and detached")):
        ax.text(x, top, f"({letter})", fontsize=10, fontweight="bold", va="baseline", ha="left")
        ax.text(x + 7.0, top, title, fontsize=8.5, fontweight="bold", va="baseline", ha="left")
    ax.text(73.0, top - 4.0, "of $\\mathbf{L}$", fontsize=8.5, fontweight="bold", va="baseline", ha="left")
    ax.plot([151.5, 155.5], [top + 1.1] * 2, color="#BFC5CC", lw=1.8)
    ax.text(156.5, top, "clean record", fontsize=7.5, va="baseline", ha="left")
    ax.text(181.0, 113.0, "RMS\nchange\n(\u00b5V)", ha="center", va="center", fontsize=7.5, linespacing=1.15)
    cax = fig.add_axes([99 / 190, (9 - 3.4) / 133, 46 / 190, 2.2 / 133])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmap), cax=cax, orientation="horizontal")
    cax.set_title("simulated severity (ground truth)", fontsize=7.5, pad=2.0)
    cb.ax.tick_params(labelsize=7.5)
    scale_bar(ax, 163.0, -3.0, (x1 - x0) / 4.0 * 0.5, mv, "0.5 s", "1 mV")
    print("LA column:", np.round(column, 3), "\nRMS change (uV):", np.round(change, 1))
    save(fig, "physics")


def fig_realmap(tag="real"):
    e = np.load(DATA / "examples_data.npz")
    noisy, rel, flags = e[f"{tag}_noisy"], e[f"{tag}_rel"], e[f"{tag}_flags"].astype(bool)
    t = np.arange(noisy.shape[0]) / FS
    vmin, vmax = float(np.percentile(rel, 1)), float(np.percentile(rel, 99.5))   # this record's own range
    H = 140
    fig, ax = canvas(H)
    x0, x1, mv = 13.0, 137.0, 4.4
    xs = x0 + t / 10.0 * (x1 - x0)
    rows = [123.0 - 8.7 * i for i in range(12)]
    means = rel.mean(0)
    for i, yy in enumerate(rows):
        s = noisy[:, i] - np.median(noisy[:, i])
        colored_line(ax, xs, yy + mv * np.clip(s, -1.3, 1.3), np.clip(rel[:, i], vmin, vmax), plt.cm.plasma, vmin, vmax, 0.8)
        ax.text(x0 - 2.0, yy, LEADS[i], ha="right", va="center", fontsize=8.5, fontweight="bold",
                color=OI["vermillion"] if flags[i] else INK)
    # time axis
    base = rows[-1] - 6.0
    ax.plot([x0, x1], [base, base], color=INK, lw=0.6)
    for s in range(0, 11, 2):
        xx = x0 + s / 10 * (x1 - x0)
        ax.plot([xx, xx], [base, base - 1.0], color=INK, lw=0.6)
        ax.text(xx, base - 1.6, f"{s}", ha="center", va="top", fontsize=7.5)
    ax.text((x0 + x1) / 2, base - 5.4, "Time (s)", ha="center", va="top", fontsize=8)
    scale_bar(ax, x1 + 3.5, base - 5.0, 0.0001, mv, "", "")
    ax.text(x1 + 4.5, base - 5.0 + mv / 2, "1 mV", va="center", fontsize=7.5)
    # per-lead mean estimate: bars with axis and values
    bx0, bx1, top = 152.0, 174.0, 0.036
    for i, yy in enumerate(rows):
        w = means[i] / top * (bx1 - bx0)
        ax.add_patch(plt.Rectangle((bx0, yy - 2.4), w, 4.8, fc=OI["vermillion"] if flags[i] else "#9AA3AD", ec="none"))
        ax.text(bx0 + w + 1.0, yy, f"{means[i]:.3f}", va="center", fontsize=7.5)
    ax.plot([bx0, bx0], [base, rows[0] + 3.5], color=INK, lw=0.6)
    ax.plot([bx0, bx1], [base, base], color=INK, lw=0.6)
    for v in (0, 0.01, 0.02, 0.03):
        xx = bx0 + v / top * (bx1 - bx0)
        ax.plot([xx, xx], [base, base - 1.0], color=INK, lw=0.6)
        ax.text(xx, base - 1.6, f"{v:g}", ha="center", va="top", fontsize=7.5)
    ax.text((bx0 + bx1) / 2, base - 5.4, "Mean estimate", ha="center", va="top", fontsize=8)
    # legend for the annotation colour
    for k, (c, lab) in enumerate(((OI["vermillion"], "annotated noisy"), ("#9AA3AD", "not annotated"))):
        ax.add_patch(plt.Rectangle((152.0, 135.4 - 3.8 * k - 0.9), 3.2, 1.9, fc=c, ec="none"))
        ax.text(156.2, 135.4 - 3.8 * k, lab, va="center", fontsize=7.5)
    cax = fig.add_axes([45 / 190, 6.6 / H, 62 / 190, 2.2 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=plt.cm.plasma), cax=cax, orientation="horizontal")
    cax.text(-0.03, 0.5, "estimated corruption\nover time", transform=cax.transAxes, ha="right", va="center", fontsize=7.5)
    cb.ax.tick_params(labelsize=7.5)
    pos, neg = means[flags], means[~flags]
    au = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    print(f"record {int(e[f'{tag}_id'])}: within-record AUROC {au:.3f}, colour range {vmin:.3f}-{vmax:.3f}")
    save(fig, "realmap")


if __name__ == "__main__":
    fig_physics()
    fig_realmap()

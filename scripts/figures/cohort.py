"""External-cohort figures: cohort flow, digitization and external validation of the photographed paper ECGs.

Needs the dataset (restricted access, https://doi.org/10.5281/zenodo.24643058) and the intermediate files of the digitization
pipeline under digitization/; see digitization/README.md. Every count is computed from the metadata and result files. The
photograph is the released, masked image; the cropped source is read only to recover the trace geometry.

Environment variables: BDECG_DATASET_DIR (unpacked dataset, default digitization/data/bd-paper-ecg) and BDECG_SHEETS_DIR
(cropped sheet images, default digitization/private/sheets).
Run:  python scripts/figures/cohort.py        (needs OpenCV)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common import DIG, FULL, LEADS, MM, OI, OUT, PREVIEW, RESULTS, TIGHT, plt, save

DATASET = Path(os.environ.get("BDECG_DATASET_DIR", DIG / "data" / "bd-paper-ecg"))
SHEETS = Path(os.environ.get("BDECG_SHEETS_DIR", DIG / "private" / "sheets"))

E2E_EXCLUDE = {"BDECG-0297", "BDECG-0343"}          # tuning sheet and second photograph, as in bd_end_to_end --exclude
MIS = {"BDECG-0247", "BDECG-0251", "BDECG-0252", "BDECG-0254"}   # SE-12 sheets first filed under the GE layout


def load():
    d = {}
    d["meta"] = pd.read_csv(DIG / "data" / "metadata.csv", keep_default_na=False)
    d["release"] = pd.read_csv(DATASET / "metadata.csv", keep_default_na=False)
    d["q"] = pd.read_csv(DIG / "data" / "external_quality.csv")
    d["se"] = pd.read_csv(DIG / "data" / "digitize_report_se12_v2.csv")
    d["lab"] = pd.read_csv(DIG / "private" / "labels_machine.csv")
    ids = pd.read_csv(DIG / "private" / "id_map.csv")
    meta = d["meta"].merge(ids[["id", "original_file", "batch"]], on=["id", "batch"])
    d["stem"] = {r: ("old_" if b == "old" and (DIG / "data" / "signals" / f"old_{Path(f).stem}.npz").exists() else "")
                 + Path(f).stem for r, f, b in zip(meta.id, meta.original_file, meta.batch)}
    return d


def counts(d):
    meta, rel, q, se, lab = d["meta"], d["release"], d["q"], d["se"], d["lab"]
    is_ge = (meta.layout == "3x4+1") & ~meta.id.isin(MIS)
    ge_ids = set(meta.id[is_ge])
    c = {"sheets": len(meta), "ge": int(is_ge.sum()), "se": int((~is_ge).sum()), "labelled": int(lab.any_label.sum())}
    labelled = lab[lab.any_label == 1].id
    c.update(lab_ge=int(labelled.isin(ge_ids).sum()), lab_se=int((~labelled.isin(ge_ids)).sum()))
    for key, mask in (("ge", rel.id.isin(ge_ids)), ("se", ~rel.id.isin(ge_ids))):
        g = rel[mask & (rel.repeat_photo_group != "")]
        c[f"{key}_rep"], c[f"{key}_grp"] = len(g), g.repeat_photo_group.nunique()
    qge = q[q.id.isin(ge_ids)]
    pub, cla = qge[qge.digitizer.str.startswith("published")], qge[qge.digitizer.str.startswith("ours")]
    c.update(ge_pub=int(pub.einthoven_corr.count()), ge_cla=int(cla.einthoven_corr.count()), ge_ok=int(pub.usable.sum()))
    t = se[~se.tuned_on]
    c.update(se_tuned=int(se.tuned_on.sum()), se_eval=len(t), se_comp=int(t.einthoven_corr.count()),
             se_cla=int(t.v1_einthoven_corr.count()), se_ok=int(((t.coverage >= 0.9) & (t.einthoven_corr >= 0.7)).sum()),
             se_cla_ok=int(((t.v1_coverage >= 0.9) & (t.v1_einthoven_corr >= 0.7)).sum()))
    # cohort of the photograph-to-diagnosis analysis, as selected by bd_end_to_end.py
    file_id = {v: k for k, v in d["stem"].items()}
    e = se.assign(id=se.file.map(file_id)).merge(lab, on="id")
    e = e[(e.any_label == 1) & ~e.id.isin(E2E_EXCLUDE)].merge(rel[["id", "repeat_photo_group"]], on="id")
    g = e.repeat_photo_group[e.repeat_photo_group != ""]
    c.update(e2e=len(e), e2e_extra_photos=int(len(g) - g.nunique()), e2e_tuned=int(e.tuned_on.sum()))
    return c


def hr_agreement(d):
    iv = pd.read_csv(DIG / "data" / "external_intervals.csv")
    tr = pd.read_csv(DIG / "private" / "transcription_GE.csv", keep_default_na=False).set_index("id")
    m = iv[(iv.digitizer == "published") & (iv.method == "median_beat")].set_index("id")
    dev = pd.to_numeric(tr.reindex(m.index).heart_rate, errors="coerce")
    ok = m.heart_rate.notna() & dev.notna()
    return m.heart_rate[ok], dev[ok]


def digitize_example(d):
    """Well-digitized SE-12 sheet at the median Einthoven correlation, with its traces in image coordinates."""
    sys.path.insert(0, str(DIG / "src"))
    import cv2
    from ecgdig.imageio import read_rgb
    from ecgdig.layout import read_layout
    from ecgdig.trace import LAYOUTS, digitize
    se = d["se"]
    se = se[~se.tuned_on & (se.coverage >= 0.9) & (se.einthoven_corr >= 0.7)].sort_values("einthoven_corr").reset_index(drop=True)
    sfile = se.file.iloc[len(se) // 2]
    sid = [k for k, v in d["stem"].items() if v == sfile][0]
    im = read_rgb(SHEETS / f"{sfile}.jpg")
    lay = read_layout(im, ocr=False)
    lay.layout = "12x1"
    mask = cv2.imread(str(DIG / "private" / "oed_masks" / f"{sfile}.png"), 0) > 40
    r = digitize(im, lay, mask)
    bg = plt.imread(DIG / "data" / "release_images" / f"{sid}.jpg")
    pxs, pxm = lay.px_per_mm_x * 25, lay.px_per_mm_y * 10
    x0 = int(np.median([p.x_right for p in lay.pulses])) + round(lay.px_per_mm_x) if lay.pulses else int(0.05 * bg.shape[1])
    traces = {}
    for slot in LAYOUTS["12x1"]["slots"]:
        if slot.row >= len(r.baselines):
            continue
        s = r.signals[:, LEADS.index(slot.lead)]
        i = np.nonzero(np.isfinite(s))[0]
        if len(i):
            y = r.baselines[slot.row] - (s[i] + r.offsets.get(slot.lead, 0)) * pxm
            traces[slot.lead] = (x0 + i / 500 * pxs, y, r.baselines[slot.row])
    return sid, bg, traces, x0, pxs, pxm


def fig_cohort(d):
    c = counts(d)
    print(c)
    H = 102
    fig = plt.figure(figsize=(FULL, H * MM))
    ax = fig.add_axes([0, 1 / H, 1, 100 / H])
    ax.set_xlim(0, 190); ax.set_ylim(-1, 99.8); ax.axis("off")

    def box(x, y, w, h, text, fc=OI["light"], bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc,
                                    ec="#505050", lw=0.7))
        ax.text(x, y, text, ha="center", va="center", fontsize=7.8, linespacing=1.35, fontweight="bold" if bold else "normal")

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.8, color="#303030", shrinkA=0, shrinkB=0))

    box(95, 94.5, 96, 9, "398 photographs of printed 12-lead ECG reports\n(a hospital in Sylhet, Bangladesh)", bold=True)
    box(170, 85.5, 34, 8, "1 byte-identical\ncopy removed", fc="white")
    arrow((95, 90), (95, 80.5)); arrow((95, 85.5), (153, 85.5))
    box(95, 76, 126, 9, f"{c['sheets']} sheets: perspective-corrected and cropped;\npatient header, clinic names, stamps and handwriting masked")
    arrow((62, 71.5), (48, 66)); arrow((128, 71.5), (142, 66))
    box(48, 61, 90, 10, f"GE MAC, 3×4 + 10-s rhythm strip: {c['ge']} sheets\n(includes {c['ge_rep']} photographs of {c['ge_grp']} repeated printouts)")
    box(142, 61, 90, 10, f"EDAN SE-12, 12×1: {c['se']} sheets\n(includes {c['se_rep']} photographs of {c['se_grp']} repeated printout)")
    arrow((48, 56), (48, 50.5)); arrow((142, 56), (142, 50.5))
    box(48, 42, 90, 17, f"Digitization (Open-ECG-Digitizer)\nlimb-lead check computable: {c['ge_pub']} sheets\n"
                        f"(classical method: {c['ge_cla']})\nusable: {c['ge_ok']} sheets")
    box(142, 42, 90, 17, f"Digitization (learned trace map + joint tracking)\n{c['se_tuned']} tuning sheets excluded: {c['se_eval']} evaluated\n"
                         f"computable: {c['se_comp']} (classical method: {c['se_cla']})\nusable: {c['se_ok']} (classical method: {c['se_cla_ok']})")
    arrow((48, 33.5), (48, 28.5)); arrow((142, 33.5), (142, 28.5))
    box(48, 23.5, 90, 10, f"Printed measurements and statements transcribed; statements\nmapped to PTB-XL superclasses (labeled sheets: {c['lab_ge']})")
    box(142, 23.5, 90, 10, f"Statements mapped to PTB-XL superclasses\n(labeled sheets: {c['lab_se']})")
    arrow((48, 18.5), (48, 14.5)); arrow((142, 18.5), (142, 14.5))
    hr = hr_agreement(d)[0]
    ge = json.loads((RESULTS / "external" / "bd_ge_test_robust.json").read_text())
    box(48, 7.2, 90, 14.4, f"Heart rate vs device: {len(hr)} printouts\n(usable, one photograph each, rate available)\n"
                         f"Classification: {ge['all']['n']} labeled printouts\n({ge['usable']['n']} usable)", fc="#FBE3D6")
    assert c["e2e_extra_photos"] == 0 and c["e2e_tuned"] == 0, c
    box(142, 7.2, 90, 14.4, f"Photograph-to-diagnosis, with and without denoising:\n{c['e2e']} labeled printouts, one photograph each\n"
                          f"(digitizer-tuning sheets excluded)", fc="#FBE3D6")
    save(fig, "cohort")


def fig_digitization(d):
    H = 74
    fig = plt.figure(figsize=(FULL, H * MM))
    # (a) photograph with digitized traces and a zoom
    sid, bg, traces, x0, pxs, pxm = digitize_example(d)
    h, w = bg.shape[:2]
    top, bot = int(0.22 * h), int(0.932 * h)
    bw = 111.0
    bh = bw * (bot - top) / w
    b = fig.add_axes([2 / 190, (66 - bh) / H, bw / 190, bh / H])
    from PIL import Image
    px = round(bw / 25.4 * 600)                      # 600 dpi at the printed width
    shown = Image.fromarray(bg[top:bot]).resize((px, round(px * (bot - top) / w)), Image.LANCZOS)
    b.imshow(np.asarray(shown), extent=[0, w, bot, top], interpolation="none", aspect="auto")
    for x, y, _ in traces.values():
        b.plot(x, y, color=OI["vermillion"], lw=0.35)
    b.set_xlim(0, w); b.set_ylim(bot, top); b.axis("off")
    b2, b3 = traces["V2"][2], traces["V3"][2]
    zx0, zx1 = x0, x0 + 1.6 * pxs
    zy0, zy1 = b2 - 1.5 * pxm, b3 + 0.9 * pxm
    b.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="#0050A0", lw=1.0))
    zw = 0.47
    zh = zw * bw * (zy1 - zy0) / (zx1 - zx0) / bh
    z = b.inset_axes([0.52, 0.04, zw, min(zh, 0.92)])
    cx0, cx1, cy0, cy1 = int(zx0), int(np.ceil(zx1)) + 1, int(zy0), int(np.ceil(zy1)) + 1
    z.imshow(bg[cy0:cy1, cx0:cx1], extent=[cx0, cx1, cy1, cy0], interpolation="none")
    for x, y, _ in traces.values():
        z.plot(x, y, color=OI["vermillion"], lw=0.7)
    z.set_xlim(zx0, zx1); z.set_ylim(zy1, zy0); z.set_xticks([]); z.set_yticks([])
    for s in z.spines.values():
        s.set_visible(True); s.set_color("#0050A0"); s.set_linewidth(1.4)
    z.set_title("zoom: V2 and V3", fontsize=7.5, pad=2, backgroundcolor="white")
    # (b) digitization quality
    q, se = d["q"], d["se"]
    ge_ids = set(d["meta"].id[(d["meta"].layout == "3x4+1") & ~d["meta"].id.isin(MIS)])
    qg = q[q.id.isin(ge_ids)]
    t = se[~se.tuned_on]
    cax = fig.add_axes([128 / 190, 12 / H, 59 / 190, 54 / H])
    for nm, v, col, ls in [("GE, Open-ECG-Digitizer", qg[qg.digitizer.str.startswith("published")].einthoven_corr, OI["blue"], "-"),
                           ("GE, classical", qg[qg.digitizer.str.startswith("ours")].einthoven_corr, OI["sky"], "--"),
                           ("SE-12, classical", t.v1_einthoven_corr, OI["orange"], "--"),
                           ("SE-12, learned + tracking", t.einthoven_corr, OI["vermillion"], "-")]:
        v = np.sort(v.dropna().to_numpy())
        cax.plot(v, 1 - np.arange(len(v)) / len(v), color=col, ls=ls, label=f"{nm} ({len(v)})")
    cax.axvline(0.7, color="black", lw=0.6, ls=":")
    cax.set_xlim(-1, 1); cax.set_ylim(0, 1.03); cax.set_xticks([-1, -0.5, 0, 0.5, 1])
    cax.set_xlabel("Einthoven correlation, x"); cax.set_ylabel("Share of sheets at or above x")
    cax.legend(loc="lower left", fontsize=7, handlelength=1.6, borderaxespad=0.2)
    for letter, x, y in (("a", 2, 68.5), ("b", 115.5, 68.5)):
        fig.text(x / 190, y / H, f"({letter})", fontsize=10, fontweight="bold")
    print("photograph:", sid, f"{w}x{h} px")
    from PIL import Image as PILImage
    OUT.mkdir(exist_ok=True)
    raster = OUT / "digitization.png"
    fig.savefig(raster, dpi=600, **TIGHT)
    with PILImage.open(raster) as im:
        rgb = im.convert("RGB")
    rgb.save(raster, dpi=(600, 600))
    rgb.save(OUT / "digitization.tiff", dpi=(600, 600), compression="tiff_lzw")
    fig.savefig(PREVIEW / "digitization.png", dpi=220, **TIGHT)
    plt.close(fig)
    print("wrote digitization (600 dpi PNG and TIFF)", rgb.size)


def fig_external(d):
    H = 76
    fig = plt.figure(figsize=(FULL, H * MM))
    a = fig.add_axes([15 / 190, 12 / H, 73 / 190, 57 / H])
    x, y = hr_agreement(d)
    mean, diff = (x + y) / 2, x - y
    bias, sd = diff.mean(), diff.std(ddof=1)
    a.scatter(mean, diff, s=10, color=OI["blue"], alpha=0.7, lw=0)
    for v, ls in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
        a.axhline(v, color="black", lw=0.7, ls=ls)
    shown = abs(round(bias, 1)) if round(bias, 1) == 0 else round(bias, 1)
    a.text(0.98, 0.97, f"n = {len(diff)}\nbias {shown:.1f} bpm\n95% LoA {bias - 1.96 * sd:.1f} to {bias + 1.96 * sd:.1f} bpm".replace("-", "−"),
           transform=a.transAxes, ha="right", va="top", fontsize=7.5)
    a.set_xlabel("Mean of digitized and device heart rate (bpm)"); a.set_ylabel("Digitized − device (bpm)")
    a.set_ylim(-50, 58)
    first = json.loads((RESULTS / "external" / "bd_ge_test.json").read_text())
    robust = json.loads((RESULTS / "external" / "bd_ge_test_robust.json").read_text())
    classes = ["NORM", "STTC", "MI", "CD", "HYP"]
    b = fig.add_axes([108 / 190, 12 / H, 80 / 190, 57 / H])
    wd = 0.27
    bars = [(first["all"], "#D9D9D9", "#6E6E6E", "Plain, all"), (robust["all"], OI["sky"], OI["sky"], "Robust, all"),
            (robust["usable"], OI["blue"], OI["blue"], "Robust, well digitized")]
    for k, (r, fc, ec, nm) in enumerate(bars):
        b.bar(np.arange(5) + (k - 1) * wd, [r["per_class"].get(cl, np.nan) for cl in classes], width=wd, color=fc, edgecolor=ec,
              lw=0.6, label=f"{nm} (n = {r['n']}; macro {r['macro_auroc']:.3f}, {len(r['classes'])} classes)")
        for i, cl in enumerate(classes):
            if cl not in r["per_class"]:
                b.text(i + (k - 1) * wd, 0.53, "n/a", ha="center", va="bottom", fontsize=7.5, rotation=90)
    b.axhline(0.5, color="black", lw=0.6, ls=":")
    b.set_xticks(range(5), classes); b.set_ylim(0.4, 1.25); b.set_yticks(np.arange(0.4, 1.01, 0.1))
    b.spines["left"].set_bounds(0.4, 1.0); b.set_ylabel("AUROC vs machine diagnosis")
    b.legend(loc="upper left", fontsize=7.2, borderaxespad=0.1)
    for letter, xx in (("a", 2), ("b", 94)):
        fig.text(xx / 190, 71 / H, f"({letter})", fontsize=10, fontweight="bold")
    print("macro:", [r["macro_auroc"] for r, *_ in bars])
    save(fig, "external")


if __name__ == "__main__":
    data = load()
    fig_cohort(data)
    fig_digitization(data)
    fig_external(data)

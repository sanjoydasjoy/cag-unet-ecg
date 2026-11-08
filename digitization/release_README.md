# Bangladeshi Paper ECG Photographs (digitized)

Phone photographs of printed 12-lead ECGs from hospitals in Bangladesh, with digitized signals, digitization-quality
measures and the measurements the ECG machine printed. Collected as the external cohort of
[PAPER TITLE, AUTHORS, YEAR, DOI].

> **Before publishing, fill in every [BRACKET] and delete this line.**

## Contents

| path | what |
|---|---|
| `metadata.csv` | one row per sheet (columns below) |
| `images/BDECG-xxxx.jpg` | the photo, perspective-flattened and cropped to the sheet; the patient header is blacked out |
| `signals/BDECG-xxxx.csv` | digitized signal, 500 Hz, 10 s (5,000 rows), mV; columns `time_s`, 12 leads, and `rhythm_strip` (GE sheets) |

Sheets: 397 in total, from two printers:

- **GE MAC, 3x4 + rhythm strip** (218 sheets). Each lead is printed for 2.5 s only, so each lead column holds 2.5 s of
  signal and is empty elsewhere; `rhythm_strip` holds the 10 s rhythm lead. Digitized with Open-ECG-Digitizer
  (Stenhede et al., npj Digit Med 2026), run on CPU with tiled inference.
- **EDAN SE-12, 12 x 1** (179 sheets). Digitized with a classical method; quality is low on these sheets
  (see `usable`). Use the images, not the signals, unless `usable` is true.

## metadata.csv

| column | meaning |
|---|---|
| `id` | study id; not derived from any patient information |
| `device` | printer type and layout |
| `image_file`, `signal_file` | relative paths; empty when not released |
| `digitizer` | which digitizer produced the signal |
| `recovered_share` | share of the printed signal recovered |
| `einthoven_corr` | correlation of lead II with lead I + lead III (should be close to 1 for a good digitization) |
| `usable` | `recovered_share` >= 0.9 and `einthoven_corr` >= 0.7 |
| `repeat_photo_group` | sheets with the same value are photos of the same printout (or, rarely, the same patient's repeat recording); **put a whole group in one split** |
| `device_no_analysis` | the machine printed "No QRS complexes found" |
| `device_heart_rate_bpm`, `device_pr_ms`, `device_qrs_ms`, `device_qt_ms`, `device_qtc_bazett_ms`, `device_rr_ms` | the machine's own measurements, as printed (GE sheets only) |

How the device values were obtained: the printed measurement block was cut out of each photo and read by a
vision-language model; digits that were not clearly legible were left empty. Check: on every sheet
with QT, QTc and rate (187 sheets), the printed QTc agrees with Bazett's formula from the printed QT and RR within 5 ms.
[If a person verified a sample: "A random sample of [n] sheets was checked by a person against the photos; [k] errors."]

## De-identification

- Everything above the first row of traces (name, ID, date, time, hospital, age, sex) is blacked out in every image.
- The clinic name printed in the EDAN SE-12 footer, and doctors' stamps, names and handwritten notes found on 11 sheets, are blacked out.
- Every released image was reviewed (header edge, footer and whole image) for remaining names, dates, IDs, signatures and handwriting;
  images that could not be cleaned were left out.
- Images were re-encoded; no embedded metadata (EXIF, GPS) remains.
- Original file names, dates and the link between study ids and patients are not released and are kept by the authors only.

## Known issues

- **Repeat photos**: 66 sheets are repeat photos of 28 printouts (see `repeat_photo_group`). Count each group once.
- SE-12 digitization is poor (median Einthoven correlation 0.22); GE digitization is good (0.86).
- Device intervals are global (all 12 leads); a single digitized lead will not match them exactly.
- No diagnosis labels, age or sex are given (age and sex could only be read by OCR, which proved unreliable); the machines'
  printed interpretation statements are not included.

## Ethics

[Ethics committee / institutional approval: name, reference number, date. Consent: obtained | waived by the committee
because ... Permission of the participating hospitals to share the data: ...]

## License and citation

[CC BY-NC-SA 4.0 | other]. Please cite: [PAPER CITATION]. Open-ECG-Digitizer is CC BY-SA 4.0.

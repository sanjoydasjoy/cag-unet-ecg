# Paper-ECG digitization

Turns smartphone photographs of printed 12-lead ECG reports into signals and compares them with what the recording device
printed. The cohort of the paper (397 sheets, GE MAC and EDAN SE-12) is not part of this repository; it is available on
request under restricted access at <https://doi.org/10.5281/zenodo.24643058>.

Patient photographs and everything derived from them belong in `private/` and `data/`, which git ignores. Install with
`pip install -e ".[digitization]"` from the repository root and run the commands below from this folder.

## Setup

- **Open-ECG-Digitizer** (CC BY-SA 4.0): clone <https://github.com/Ahus-AIM/Open-ECG-Digitizer> into
  `third_party/Open-ECG-Digitizer` (the paper used commit `97a1508`) and install its requirements in a separate environment
  at `third_party/oed_env`. Its two scripts are run from the tool's folder, as shown in their docstrings.
- **Recording-site names**: the identifier filter (`src/ecgdig/phi.py`) removes generic identifier patterns. Add the names
  your site prints (hospital, area), one regular expression per line, to `private/site_terms.txt` or to the file named by
  `ECGDIG_SITE_TERMS`. Always check redacted images by eye.
- **Paths**: `BDECG_SHEETS_DIR` (cropped sheets, default `private/sheets`), `PTBXL_ROOT`, `PTBXL_PLUS_ROOT`.

## Pipeline

| Step | Script |
|---|---|
| 1. Detect, flatten and crop each sheet | `crop_sheets.py` |
| 2. Remove the header and assign an id | `anonymize_batch.py` |
| 3. Review the redacted images | `make_qa_sheets.py`, `release_masks.py` |
| 4. Digitize the GE sheets | `run_open_digitizer.py` |
| 5. Digitize the SE-12 sheets | `digitize_sheets.py`, `oed_signal_masks.py`, `digitize_se12_v2.py` |
| 6. Read the printed measurements and statements | `measurement_crops.py`, `merge_transcription.py`, `statement_crops.py` |
| 7. Map statements to diagnostic superclasses | `build_labels.py` |
| 8. Find repeated photographs of one printout | `find_duplicates.py` |
| 9. Digitization quality and agreement with the device | `external_validation.py` |
| 10. Classification of the digitized sheets | `../scripts/external/bd_ge_test.py`, `../scripts/external/bd_end_to_end.py` |

Checks of the method itself use PTB-XL only: `synthetic_check.py` (render, digitize and compare) and `delineator_check.py`
(interval delineator against GE 12SL).

In the paper, the printed values and statements were first read from the crops by an AI model and were then checked against
the image of every sheet by the first author. The Bazett consistency check in `merge_transcription.py` is an additional
automatic check.

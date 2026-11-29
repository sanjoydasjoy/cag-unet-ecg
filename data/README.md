# Data

## Included

| Folder | Content | Source |
|---|---|---|
| `splits/` | record lists (`ecg_id`) of every split with their SHA-256 in `MANIFEST_INFO.json` | derived from PTB-XL metadata |
| `calibration/` | tables of total signal-to-noise ratio shared by the noise models | `scripts/simulator/calibrate_severity.py` |
| `noise_pools/` | baseline-wander, electrode-motion and muscle noise resampled to 500 Hz | MIT-BIH Noise Stress Test Database |

| Split | PTB-XL folds | Records | Use |
|---|---|---|---|
| `clean_train` | 1–8, no noise annotation | 13,283 | training |
| `clean_val` | 9, no noise annotation | 1,623 | validation |
| `clean_test` | 10, no noise annotation | 1,652 | test, simulated noise |
| `realnoise_dev` | 1–9, noise annotated | 4,433 | simulator tuning and development |
| `realnoise_test` | 10, noise annotated | 517 | test, real noise |
| `electrode_problems_case_series` | all, electrode problem annotated | 28 | case series |

Records with a pacemaker are excluded from every split. The manifests are checked against their hashes when loaded.

## To download

**PTB-XL 1.0.3** (required for training and evaluation):
<https://physionet.org/content/ptb-xl/1.0.3/>. Place it in `data/ptbxl/` or set `PTBXL_ROOT`.

```bash
wget -r -N -c -np -nH --cut-dirs=3 -P data/ptbxl https://physionet.org/files/ptb-xl/1.0.3/
python scripts/data/check_ptbxl_integrity.py
```

**PTB-XL+** (only for the comparison of intervals with the GE 12SL measurements):
<https://physionet.org/content/ptb-xl-plus/>. Place `features/12sl_features.csv` under `data/ptbxl_plus/` or set
`PTBXL_PLUS_ROOT`.

**MIT-BIH Noise Stress Test Database** (only to rebuild the noise pools):
<https://physionet.org/content/nstdb/1.0.0/>.

```bash
python scripts/data/prepare_nstdb_noise_pools.py --nstdb-root data/nstdb_raw
```

## External paper-ECG cohort

Not included. It is available on request under restricted access:
<https://doi.org/10.5281/zenodo.24099924>.

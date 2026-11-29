# Third-party data and software

The MIT License of this repository covers the code written for this project. The items below keep their own terms.

## Data redistributed or derived here

| Item | Where | Licence |
|---|---|---|
| PTB-XL 1.0.3 (Wagner et al., *Sci. Data* 7, 154, 2020) | `data/splits/`, `results/`, signals in `results/figure_data/`, thumbnails in `scripts/figures/tikz/assets/` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| MIT-BIH Noise Stress Test Database 1.0.0 (Moody, Muldrow and Mark, *Computers in Cardiology*, 1984) | `data/noise_pools/` (resampled to 500 Hz) | [Open Data Commons Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/) |

Both are distributed through PhysioNet (Goldberger et al., *Circulation* 101, e215, 2000).

## Used but not included

| Item | Use | Terms |
|---|---|---|
| PTB-XL+ (Strodthoff et al., *Sci. Data* 10, 279, 2023) | reference ECG intervals | see its PhysioNet page |
| [Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer) (Stenhede et al., *npj Digit. Med.*, 2026) | digitization of the paper ECGs; cloned by the user into `digitization/third_party/` | CC BY-SA 4.0 |
| Bangladeshi paper-ECG cohort | external validation | restricted access, <https://doi.org/10.5281/zenodo.24643058> |

## Reimplemented methods

- **CBAM-DAE** (Chorney et al., *Biomed. Signal Process. Control* 86, 105242, 2023): `src/cagunet/baselines/cbam_dae/` is a
  PyTorch translation of the architecture published at <https://github.com/weschorney/ecgdaecopy> (commit `ee7a7ef`). That
  repository states no licence and its files are not included here; contact its author before reusing this part outside
  research.
- **Diagnostic classifier**: architecture and training recipe of the PTB-XL benchmark (Strodthoff et al., *IEEE J. Biomed.
  Health Inform.* 25, 1519–1528, 2021). The benchmark's code is not included.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.

# CAG-UNet: electrode-level artifact simulation and corruption-aware 12-lead ECG reconstruction


<div align="center">

[![python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![gpu](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/data-center/tesla-t4/)
[![data](https://img.shields.io/badge/Data-PTB--XL-purple)](https://physionet.org/content/ptb-xl/)
[![noise](https://img.shields.io/badge/Noise-MIT--BIH%20NSTDB-purple)](https://physionet.org/content/nstdb/) <br>
[![release](https://img.shields.io/github/v/release/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases)
[![weights](https://img.shields.io/badge/Weights-Download-orange?logo=github)](https://github.com/sanjoydasjoy/cag-unet-ecg/releases/latest)
[![dataset](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24643058-blue)](https://doi.org/10.5281/zenodo.24643058)
[![cite](https://img.shields.io/badge/Cite-CITATION.cff-blue)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/CITATION.cff)
[![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/sanjoydasjoy/cag-unet-ecg/tree/main/tests) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/sanjoydasjoy/cag-unet-ecg/blob/main/LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/pulls)
[![contributors](https://img.shields.io/github/contributors/sanjoydasjoy/cag-unet-ecg.svg)](https://github.com/sanjoydasjoy/cag-unet-ecg/graphs/contributors)
[![last commit](https://img.shields.io/github/last-commit/sanjoydasjoy/cag-unet-ecg)](https://github.com/sanjoydasjoy/cag-unet-ecg/commits)
[![stars](https://img.shields.io/github/stars/sanjoydasjoy/cag-unet-ecg?style=social)](https://github.com/sanjoydasjoy/cag-unet-ecg/stargazers)

</div>



# Hugging Face

Code for the paper *Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead ECG, with
real-noise and paper-ECG external validation* by Sanjoy Das Joy, Arfatul Islam Asif, Unayes Ahmed Khan, Abdullah Al Noman and
Mohammad Shahidur Rahman.

ECG artifacts arise at the electrodes and reach the leads through the lead equations, while denoisers are usually trained on
noise added to each lead. This repository contains

- a simulator that generates motion, muscle, baseline and powerline artifacts, right-leg-drive failure, lead-off and cable
  reversal on the electrodes, projects them to the 12 leads and returns per-lead and per-electrode severity;
- CAG-UNet, a U-Net whose gating and feature-wise modulation are conditioned on a Monte Carlo dropout estimate of where the
  record is corrupted, with the comparison models (additive, dipole and mixed training noise; U-Net and CBAM-DAE baselines);
- evaluation on PTB-XL (simulated noise, real annotated noise, diagnostic classification) and the digitization pipeline for an
  external cohort of photographed paper ECGs;
- the per-record result files behind the tables and figures.

![Electrode-level artifact simulator](docs/figures/simulator.png)

![CAG-UNet](docs/figures/network.png)

## Main results

PTB-XL test fold, electrode-level test noise, models trained on electrode-level noise (1,652 records; mean over three seeds
unless noted). Real noise: 517 test records with annotated noise; the ratio is the beat residual of the output over that of the
input (lower means more noise removed).

| Model | RMSE (µV) | Parameters | Real-noise beat residual ratio |
|---|---|---|---|
| Noisy input | 48.1 | – | 1.000 |
| CBAM-DAE (1 seed) | 29.1 | 216,804 | 0.964 |
| U-Net | 24.3 | 517,292 | 0.986 |
| Base U-Net | 23.2 | 571,552 | 0.988 |
| Multi-task U-Net | 23.5 | 572,630 | 0.988 |
| Concat-conditioned U-Net | 23.0 | 576,098 | 0.988 |
| **CAG-UNet** | **22.3** | 627,346 | 0.990 |

CBAM-DAE removes the most beat residual on real noise but changes the QRS amplitude and the lead equations more than the
U-Nets do; the paper reports all three measures together. The CAG-UNet corruption output ranks annotated noisy leads within a
record with AUROC 0.784. On the external paper ECGs, a digitization-robust classifier reaches a macro AUROC of 0.836 against the
diagnoses printed by the recording devices (126 sheets, exploratory).

## Installation

Python 3.10 or newer. Clone or download the repository, then from its root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # pick the build for your hardware at https://pytorch.org
pip install -e .                     # add ".[digitization,dev]" for the paper-ECG pipeline and the tests
```

The package must be installed in editable mode (`-e`) because it reads `configs/` and `data/` from the repository. The weights
of the paper were trained with PyTorch 2.11 on a Tesla T4.

## Data

Download PTB-XL 1.0.3 from PhysioNet into `data/ptbxl/`, or point the `PTBXL_ROOT` environment variable at it:

```bash
python scripts/data/check_ptbxl_integrity.py
```

The record lists of every split (`data/splits/`), the severity tables (`data/calibration/`) and the noise pools derived from
the MIT-BIH Noise Stress Test Database (`data/noise_pools/`) are included. See [data/README.md](data/README.md).

## Pretrained models

The weights are attached to the repository release as `cagunet-checkpoints.zip`. Unpack it into `checkpoints/`; checksums are
in `checkpoints/SHA256SUMS.txt` (see [checkpoints/README.md](checkpoints/README.md)).

```python
import torch
import wfdb

from cagunet.config import load_config
from cagunet.evaluation.denoisers import load_denoiser
from cagunet.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch
from cagunet.pipeline.runtime_settings import RuntimeSettings

cfg, paths = load_config()
device = torch.device("cpu")
model = load_denoiser("checkpoints/runs/m2_rel_electrode_u1_w128_conv_s0/best_model.pt",
                      noise_pools_dir=paths.noise_pools_dir, device=device)
front_end = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=device,
                                            model_variant="m0", settings=RuntimeSettings.from_config(cfg))

signal, _ = wfdb.rdsamp(str(paths.ptbxl_root / "records500/17000/17420_hr"))
x = torch.tensor(signal, dtype=torch.float32)  # (5000, 12), mV, 500 Hz, leads I, II, III, aVR, aVL, aVF, V1-V6
_, normalized, offset, scale = front_end.prepare_real_input(x.unsqueeze(0))
with torch.no_grad():
    output, corruption = model.run(normalized, None)
denoised_mv = output * scale + offset          # (1, 5000, 12)
corruption_per_lead = corruption.mean(dim=1)   # estimated corruption of each lead
```

## Reproducing the paper

From the included result files (no dataset or GPU needed):

```bash
python scripts/analysis/make_paper_tables.py
python scripts/analysis/analyze_extra.py --cross results/test/cross_test.csv.gz --real results/test/real_test.csv.gz --out outputs/report_hypotheses.md
python scripts/analysis/analyze_downstream.py --csv results/test/downstream_test.csv.gz results/test/downstream_real.csv.gz --out outputs/report_downstream.md
python scripts/figures/build_figures.py
```

The schematic figures need `pdflatex` and Poppler. The classification report takes a few minutes on a laptop.

| Paper content | Command | Output |
|---|---|---|
| Metric, cross-noise, ablation, real-noise, component and external tables | `analysis/make_paper_tables.py` | `outputs/tables/` |
| Hypotheses H1–H3 | `analysis/analyze_extra.py` | report, section C |
| Hypothesis H4 and classification table | `analysis/analyze_downstream.py` | report |
| Figures from PTB-XL results | `figures/build_figures.py` | `outputs/figures/` |
| External-cohort figures | `figures/build_figures.py --cohort` | needs the restricted dataset |
| Parameters and CPU time per record | `evaluate/benchmark_inference.py` | needs weights; times depend on hardware |
| Post hoc analyses (calibration, intervals, case series) | `analysis/posthoc_analyses.py` | needs PTB-XL, PTB-XL+ and weights |

To regenerate the result files from the released weights, run `bash scripts/reproduce/evaluate_test.sh` (PTB-XL and a GPU).

## Training

`scripts/reproduce/train_all.sh` lists the exact command of every run. For example:

```bash
# proposed model, electrode-level noise
python scripts/train/train.py --model-variant m2 --reliability-head --backbone u1 --d-model 128 --mode electrode \
    --base-seed 0 --epochs 40 --batch-size 8 --num-workers 3 --amp --run-id m2_rel_electrode_u1_w128_conv_s0

# multi-lead U-Net baseline
python scripts/train/train_baseline.py --model unet12 --mode electrode --base-seed 0 --epochs 40 --batch-size 8 \
    --num-workers 3 --amp --output-dir outputs/runs --run-id unet12_electrode_conv_s0
```

`--mode` selects the training noise: `baseline` (additive), `dipole`, `electrode` or `mixed`. Training stops early on the
validation error, and an interrupted run continues with `--resume outputs/runs/<run-id>/last_model.pt`.

## External cohort of paper ECGs

The photographs, digitized signals and device measurements are available on request under restricted access at
[doi:10.5281/zenodo.24643058](https://doi.org/10.5281/zenodo.24643058). The digitization pipeline is described in
[digitization/README.md](digitization/README.md). The repository contains no patient data; only aggregate results are
included in `results/external/`.

## Tests

```bash
pytest
```

Tests that need PTB-XL or a GPU are skipped when these are absent.

## Repository layout

```
configs/                 settings shared by training and evaluation
data/                    split lists, severity tables, noise pools
src/cagunet/
  corruption/            additive noise model
  corruption_electrode/  electrode-level and dipole noise models
  preprocess/            device filter and input normalization
  uncertainty/           corruption estimator
  encoder/, pipeline/    U-Net trunk, conditioning and gated output head
  baselines/             band-pass filter, CBAM-DAE, U-Net
  training/, evaluation/ training loops and metrics
scripts/                 data, train, evaluate, analysis, figures, simulator, external, reproduce
digitization/            photograph-to-signal pipeline for paper ECGs
results/                 per-record result files and figure inputs
tests/                   unit tests
```

Model and run names used in the code are explained in [docs/CODE_MAP.md](docs/CODE_MAP.md).

## Citation

Please cite the paper and, if you use the external cohort, the dataset. Citation metadata is in
[CITATION.cff](CITATION.cff).

```bibtex
@misc{joy2026cagunet,
  title  = {Electrode-level artifact simulation and corruption-aware gated reconstruction of the 12-lead {ECG},
            with real-noise and paper-{ECG} external validation},
  author = {Joy, Sanjoy Das and Asif, Arfatul Islam and Khan, Unayes Ahmed and Noman, Abdullah Al and Rahman, Mohammad Shahidur},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and ethics

The code is released under the [MIT License](LICENSE). Data and third-party components keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The paper-ECG cohort was collected with the approval of the SUST Research
Ethics Board, Shahjalal University of Science and Technology (Ref. SREB/SAST/CSE/03(2026)) and is not covered by the MIT
License.

This is research software. It is not a medical device and must not be used for clinical decisions.


# Result files

These files are the output of the evaluation scripts on the released weights. PTB-XL records are identified by `ecg_id`.

| Folder | Content | Produced by |
|---|---|---|
| `test/cross_test.csv.gz` | per record and model: reconstruction metrics on each simulated test noise | `eval_cross_arm.py` |
| `test/real_test.csv.gz` | per record and model: reference-free measures and corruption estimates on real noise | `eval_real_noise.py` |
| `test/downstream_test.csv.gz`, `downstream_real.csv.gz` | classifier probabilities on clean, noisy and reconstructed signals | `eval_downstream.py` |
| `test/test_manifest.json` | SHA-256 of the analysis plan and of the 24 checkpoints evaluated on the test splits | test run |
| `ladder/` | seeds 1 and 2 of the two intermediate U-Net variants | `eval_cross_arm.py`, `eval_real_noise.py` |
| `ablation_components/` | U-Net trained with one simulator component removed | `eval_cross_arm.py`, `eval_real_noise.py` |
| `external/` | aggregate results on the paper-ECG cohort (no per-sheet data) | `scripts/external/` |
| `figure_data/` | signals of the example records shown in the figures (from PTB-XL, CC BY 4.0) | `scripts/figures/make_*.py` |

The converged no-coupling model of the ablation is in `continue_nocoupling_*`; the `nocoupling` rows of `components_1_*` come
from its first, unfinished training run and are not used in the paper.

Common columns: `checkpoint` (run name), `label` and `train_arm` (model and training noise, see
[docs/CODE_MAP.md](../docs/CODE_MAP.md)), `eval_arm` (test noise), `in_*` / `out_*` (noisy input / model output), `sev_mean`
(simulated severity), `rel_*` (estimated corruption per lead), `noisy_*` (PTB-XL noise annotation per lead). Signal errors
are in millivolts; the paper reports microvolts.

Bootstrap intervals recomputed by `make_paper_tables.py` for the component ablation can differ from the printed ones in the
fourth decimal because of the resampling draws.

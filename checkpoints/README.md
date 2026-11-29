# Weights

The weights are distributed as `cagunet-checkpoints.zip` attached to the repository release. Unpack it into this folder:

```bash
python -m zipfile -e cagunet-checkpoints.zip checkpoints/
cd checkpoints && sha256sum -c SHA256SUMS.txt
```

| Folder | Content |
|---|---|
| `runs/` | the 24 models of the test evaluation (hashes also in `results/test/test_manifest.json`) |
| `runs_ladder/` | seeds 1 and 2 of the multi-task and concat-conditioned U-Nets |
| `runs_ablation/` | U-Nets trained with one simulator component removed |
| `downstream/` | diagnostic classifier trained on clean PTB-XL |
| `ge_layout/`, `ge_layout_robust/` | classifiers for the 3×4 paper layout (external cohort) |
| `se12_robust/`, `se12_lead_quality/` | 10-s classifiers made robust to digitization errors (external cohort) |

Each run folder holds `best_model.pt` (lowest validation error, with its settings) and `run_summary.json`. The classifiers
are loaded with `cagunet.evaluation.ecg_classifier.load_classifier`, the denoisers with
`cagunet.evaluation.denoisers.load_denoiser`.

The weights were trained on PTB-XL (CC BY 4.0). They are research artefacts, not a medical device.

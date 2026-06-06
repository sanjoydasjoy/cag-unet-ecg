# ECG Thesis Pipeline

This folder is your implementation workspace for the thesis pipeline.

- Raw datasets stay in sibling folders (e.g. `../ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/`).
- All paths and experiment knobs live in `configs/default.yaml`.

## Project structure (keep this stable)

```
ecg_thesis/
	configs/                # YAML configs (single source of truth)
	data/
		clean/                # optional pointers/notes only (do not copy+corrupt datasets here)
		noise_pools/          # precomputed reusable noise traces (small, reusable)
			baseline_wander/
			emg/
			motion/
			impedance/
			powerline/
	outputs/                # generated outputs (plots, cached dicts, logs)
		plots/
		impedance_dict/
	src/
		thesis_pipeline/      # python package (loaders, corruption, preprocessing, etc.)
	scripts/                # see scripts/README.md (3 folders, 10 scripts)
		pipeline/             # train, eval, replay
		experiments/          # BAFF, convergence, ablations
		diagnostics/          # FiLM / param audits
	docs/                   # design + mapping docs
```

Core design: **hybrid dynamic corruption**
- never permanently corrupt clean ECG
- precompute heavy corruption components into `data/noise_pools/`
- dynamically sample + mix corruptions at runtime

## Quick start

1. (Optional) Create a venv.
2. Install dependencies when ready (see `requirements.txt`).
3. See **`scripts/README.md`** for all commands.

```powershell
cd d:\VSCode\THESIS\Defense-Setup\ecg_thesis
$env:PYTHONPATH='src'
python scripts/pipeline/train_stage2_to_stage7.py --help
```

## Stage 2 — noise pools (one-time setup)

```powershell
python scripts/pipeline/prepare_nstdb_noise_pools.py --nstdb-root data/raw/nstdb/1.0.0 --target-fs 500
```

Corruption engines live in `src/thesis_pipeline/corruption/` and `corruption_latent/`. See `docs/corruption_spec.md`.

## How this maps to your thesis stages

See `docs/pipeline.md` for the stage-by-stage mapping and implementation checklist.

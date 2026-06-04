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
	scripts/                # runnable entrypoints
	docs/                   # design + mapping docs
```

Core design: **hybrid dynamic corruption**
- never permanently corrupt clean ECG
- precompute heavy corruption components into `data/noise_pools/`
- dynamically sample + mix corruptions at runtime

## Quick start

1. (Optional) Create a venv.
2. Install dependencies when you’re ready (see `requirements.txt`).
3. Run dataset integrity + metadata checks:

```powershell
cd d:\VSCode\THESIS\Defense-Setup\ecg_thesis
python -m scripts.check_ptbxl_integrity
python -m scripts.inspect_ptbxl_metadata
```

## Stage 2 — Artifact / corruption injection

- Baseline engine: `src/thesis_pipeline/corruption/`
- Experimental latent engine: `src/thesis_pipeline/corruption_latent/`
- Docs: `docs/corruption_spec.md`, `docs/latent_model_spec.md`

Validation utilities:

```powershell
# Strict SNR scaling correctness
python -m scripts.validate_snr --snr-db 10

# Build fs500 NSTDB noise pools from raw PhysioNet download
python -m scripts.prepare_nstdb_noise_pools --nstdb-root data/raw/nstdb/1.0.0 --target-fs 500

# PSD sanity fractions for NSTDB noise pools (requires pools under data/noise_pools/nstdb/...)
python -m scripts.validate_psd --fs 500 --out outputs/plots/psd_noise_pools_fs500.png

# Clean vs corrupted overlay (baseline)
python -m scripts.visualize_corruption --system baseline --fs 500 --seconds 10 --out outputs/plots/overlay_baseline_fs500.png

# Clean vs corrupted overlay (latent coupled)
python -m scripts.visualize_corruption --system latent --fs 500 --seconds 10 --out outputs/plots/overlay_latent_fs500.png
```

## How this maps to your thesis stages

See `docs/pipeline.md` for the stage-by-stage mapping and implementation checklist.

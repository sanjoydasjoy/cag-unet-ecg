"""Generate the import-ready Kaggle notebooks for the main runs (train-to-convergence protocol) and the evaluation.

All notebooks are built for background runs (Save & Run All / Commit): every value is set here, nothing is edited
on Kaggle. Each training run stops by early stopping (patience 5, max 40 epochs) or by its time budget, so every
notebook stays inside Kaggle's 12 h limit; a run stopped by the budget is marked "converged": false in its
run_summary.json. New runs carry "_conv_" in their names; the evaluation uses only those.

  python scripts/setup/build_kaggle_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebooks"
TEMPLATE = NB_DIR / "kaggle_pipeline_check_electrode_seed1.ipynb"
NL = chr(10)
PARA = NL + NL
TAG = "_conv_"
MAX_EPOCHS = 40
PATIENCE = 5
WORKERS = 3  # Kaggle GPU machines have 4 CPUs
HOURS_PROPOSED = 5.3  # 2 runs per notebook
HOURS_BASELINE = 2.6  # 4 runs per notebook
INPUTS_TRAIN = "Inputs: `ecg-thesis-code` (latest version) and your PTB-XL dataset. Settings: GPU T4 x2, Internet On."

CODE_GLOB = 'code_src = [Path(p).parent for p in glob.glob("/kaggle/input/**/ecg_thesis/src", recursive=True)]' + NL
CODE_PICK = (
    CODE_GLOB
    + "# Use ONLY the ecg-thesis-code dataset: notebook outputs added as inputs carry older copies of the code." + NL
    + 'code_src = [p for p in code_src if "ecg-thesis-code" in str(p)]' + NL
)

SUMMARY = '''
# Summary of the runs in this notebook (also in each runs/<run>/run_summary.json)
import json, glob
for f in sorted(glob.glob(f"{RUNS}/*/run_summary.json")):
    d = json.load(open(f))
    print(f"{d['run_id']:40s} epochs={d['epochs_completed']:3d} stop={d['stop_reason']:15s} "
          f"converged={d['converged']} best_epoch={d['best_epoch'] + 1} best_val_rmse_mv={d['best_val_rmse_mv']:.5f}")
'''

PROPOSED_CELL = f'''# Proposed model, train to convergence: early stopping (patience {PATIENCE}), max {MAX_EPOCHS} epochs, fp16, seed 0
BACKBONE, WIDTH = "v1", 128      # frozen by model selection
ARM, SEED = "__ARM__", 0
RUNGS = __RUNGS__
RUNS = "/kaggle/working/runs"
LADDER = {{"R0": ("m0", False), "R1": ("m0", True), "R2": ("m1", True), "R3": ("m2", True)}}
for rung in RUNGS:
    variant, rel = LADDER[rung]
    run_id = f"{{variant}}{{'_rel' if rel else ''}}_{{ARM}}_{{BACKBONE}}_w{{WIDTH}}{TAG}s{{SEED}}"
    run_dir = f"{{RUNS}}/{{run_id}}"
    if os.path.exists(f"{{run_dir}}/run_summary.json"):
        print("already finished, skipping:", run_id)
        continue
    cmd = [sys.executable, "-u", "scripts/pipeline/train_stage2_to_stage7.py",
           "--model-variant", variant, "--mode", ARM, "--backbone", BACKBONE, "--d-model", str(WIDTH),
           "--epochs", "{MAX_EPOCHS}", "--early-stop-patience", "{PATIENCE}", "--schedule", "plateau",
           "--max-hours", "{HOURS_PROPOSED}", "--batch-size", "8", "--num-workers", "{WORKERS}",
           "--base-seed", str(SEED), "--amp", "--output-dir", RUNS, "--run-id", run_id]
    if rel:
        cmd.append("--reliability-head")
    if os.path.exists(f"{{run_dir}}/last_model.pt"):
        cmd += ["--resume", f"{{run_dir}}/last_model.pt"]
        print("resuming:", run_id)
    run_live(cmd)
''' + SUMMARY

BASELINES_CELL = f'''# Published / control baselines under the SAME protocol (train to convergence, fp16, seed 0)
ARMS = __ARMS__
MODELS = ["unet12", "cbam_dae"]
SEED = 0
RUNS = "/kaggle/working/runs"
for arm in ARMS:
    for model in MODELS:
        run_id = f"{{model}}_{{arm}}{TAG}s{{SEED}}"
        run_dir = f"{{RUNS}}/{{run_id}}"
        if os.path.exists(f"{{run_dir}}/run_summary.json"):
            print("already finished, skipping:", run_id)
            continue
        cmd = [sys.executable, "-u", "scripts/pipeline/train_baseline.py", "--model", model, "--mode", arm,
               "--epochs", "{MAX_EPOCHS}", "--early-stop-patience", "{PATIENCE}", "--max-hours", "{HOURS_BASELINE}",
               "--batch-size", "8", "--num-workers", "{WORKERS}", "--base-seed", str(SEED), "--amp",
               "--output-dir", RUNS, "--run-id", run_id]
        if os.path.exists(f"{{run_dir}}/last_model.pt"):
            cmd += ["--resume", f"{{run_dir}}/last_model.pt"]
            print("resuming:", run_id)
        run_live(cmd)
''' + SUMMARY

EVAL_PTBXL_PLUS = '''# 2. PTB-XL+ device measurements (official PTB-XL companion, PhysioNet, CC-BY 4.0): only the two feature tables
import urllib.request
PLUS = Path("/kaggle/working/ptb-xl-plus/features"); PLUS.mkdir(parents=True, exist_ok=True)
for name in ("12sl_features.csv", "unig_features.csv"):
    dest = PLUS / name
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(f"https://physionet.org/files/ptb-xl-plus/1.0.1/features/{name}", dest)
            n = sum(1 for _ in open(dest)) - 1
            print(name, n, "rows")
            if n >= 20000:
                break
            print("  truncated, retrying")
        except Exception as e:
            print("  download error:", e)
# analyze_real_noise.py refuses tables with < 20000 rows, so a failed download only skips the interval comparison.
'''

EVAL_CROSS = f'''# 3. Synthetic cross-noise evaluation of every "{TAG}" checkpoint in the inputs (validation split). Log: eval/cross.log
env = {{**os.environ, "PYTHONPATH": str(WORK / "src")}}
EVAL = Path("/kaggle/working/eval"); EVAL.mkdir(parents=True, exist_ok=True)
def run_logged(cmd, log, minutes):
    try:
        with open(EVAL / log, "w") as f:
            subprocess.run(cmd, cwd=WORK, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=minutes * 60, check=True)
        print(log, "finished")
    except subprocess.TimeoutExpired:
        print(log, "TIMEOUT: continuing with the partial file")
    except subprocess.CalledProcessError as e:
        print(log, "FAILED, exit code", e.returncode)
    print("".join(open(EVAL / log).readlines()[-8:]))
run_logged([sys.executable, "-u", "scripts/experiments/eval_cross_arm.py", "--runs-root", "/kaggle/input", "--require-tag", "{TAG}",
            "--split", "val", "--batch-size", "8", "--max-minutes", "200", "--out", str(EVAL / "cross_val.csv")], "cross.log", 220)
'''

EVAL_REAL = f'''# 4. Real-noise evaluation (1000 real noisy records from realnoise_dev; realnoise_test stays untouched). Log: eval/real.log
run_logged([sys.executable, "-u", "scripts/experiments/eval_real_noise.py", "--runs-root", "/kaggle/input", "--require-tag", "{TAG}",
            "--split", "realnoise_dev", "--max-records", "1000", "--batch-size", "8", "--max-minutes", "120",
            "--out", str(EVAL / "real_dev.csv")], "real.log", 140)
'''

EVAL_REPORTS = '''# 5. Reports (saved as eval/report_cross.md and eval/report_real.md)
for script, csv_name, out, extra in (("analyze_cross_arm.py", "cross_val.csv", "report_cross", []),
                                     ("analyze_real_noise.py", "real_dev.csv", "report_real", ["--ptbxl-plus-dir", "/kaggle/working/ptb-xl-plus"])):
    if not (EVAL / csv_name).exists():
        print("missing", csv_name); continue
    r = subprocess.run([sys.executable, f"scripts/experiments/{script}", str(EVAL / csv_name), *extra, "--out", str(EVAL / out)],
                       cwd=WORK, env=env, capture_output=True, text=True)
    print(r.stdout[-6000:]); print(r.stderr[-1500:])
'''

PROPOSED_NOTEBOOKS = (
    ("kaggle_conv_electrode_core.ipynb", "electrode", ["R0", "R3"], "core comparison on electrode-physics noise"),
    ("kaggle_conv_electrode_ablation.ipynb", "electrode", ["R1", "R2"], "ablation rungs on electrode-physics noise"),
    ("kaggle_conv_additive.ipynb", "baseline", ["R0", "R3"], "additive NSTDB noise arm"),
    ("kaggle_conv_dipole.ipynb", "dipole", ["R0", "R3"], "dipole noise arm"),
    ("kaggle_conv_mixed.ipynb", "mixed", ["R0", "R3"], "mixed-noise arm"),
)
BASELINE_NOTEBOOKS = (
    ("kaggle_conv_baselines_A.ipynb", ["baseline", "dipole"]),
    ("kaggle_conv_baselines_B.ipynb", ["electrode", "mixed"]),
)
SUPERSEDED = ("kaggle_train_baselines_A.ipynb", "kaggle_train_baselines_B.ipynb", "kaggle_train_mixed_proposed.ipynb")


def _code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def _template_cells() -> tuple[dict, dict, dict]:
    nb = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    cells = {"".join(c["source"]).split(NL, 1)[0]: c for c in nb["cells"] if c["cell_type"] == "code"}
    setup = next(c for k, c in cells.items() if k.startswith("# 1. Setup"))
    runner = next(c for k, c in cells.items() if k.startswith("# 5a."))
    src = "".join(setup["source"])
    if CODE_GLOB not in src:
        raise RuntimeError("Setup cell changed: cannot apply the ecg-thesis-code selection")
    src = src.replace(CODE_GLOB, CODE_PICK).replace(
        "Add the ecg-thesis-code dataset as an input.", "Add the ecg-thesis-code dataset (exact name) as an input."
    )
    return nb, _code(src), runner


def write(name: str, cells: list[dict], template: dict) -> None:
    for c in cells:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), name, "exec")  # never ship a cell with a syntax error
    (NB_DIR / name).write_text(json.dumps({**template, "cells": cells}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", name)


def main() -> None:
    template, setup, runner = _template_cells()
    for name, arm, rungs, what in PROPOSED_NOTEBOOKS:
        cell = PROPOSED_CELL.replace("__ARM__", arm).replace("__RUNGS__", json.dumps(rungs))
        write(name, [
            _md(f"# Proposed model {' and '.join(rungs)}: {what}" + PARA
                + f"Train to convergence (early stopping, max {MAX_EPOCHS} epochs, at most {HOURS_PROPOSED} h per run). "
                + f"Run as **Save & Run All (Commit)**. {INPUTS_TRAIN}"),
            setup, runner, _code(cell),
        ], template)
    for name, arms in BASELINE_NOTEBOOKS:
        write(name, [
            _md(f"# Baselines U-Net and CBAM-DAE on the {' and '.join(arms)} arms" + PARA
                + f"Same data, noise, normalization and convergence rule as the proposed model (at most {HOURS_BASELINE} h "
                + f"per run, 4 runs). Run as **Save & Run All (Commit)**. {INPUTS_TRAIN}"),
            setup, runner, _code(BASELINES_CELL.replace("__ARMS__", json.dumps(arms))),
        ], template)
    outputs = ", ".join(f"`{n[:-6]}`" for n, *_ in PROPOSED_NOTEBOOKS) + ", " + ", ".join(f"`{n[:-6]}`" for n, _ in BASELINE_NOTEBOOKS)
    write("kaggle_eval_all.ipynb", [
        _md("# Full evaluation: every train-to-convergence checkpoint, synthetic cross-noise + real noise" + PARA
            + "Run as **Save & Run All (Commit)** after all training notebooks are finished. About 3 GPU hours, hard time "
            "limits. Inputs: `ecg-thesis-code` (latest), your PTB-XL dataset, and the OUTPUTS of the notebooks "
            + outputs + " (Add Input -> Your Work -> Notebooks). Only runs named with `" + TAG + "` are evaluated. "
            "Settings: GPU T4 x2, Internet On." + PARA
            + "Results in the Output tab: `eval/report_cross.md`, `eval/report_real.md`, the per-record CSVs and logs."),
        setup, _code(EVAL_PTBXL_PLUS), _code(EVAL_CROSS), _code(EVAL_REAL), _code(EVAL_REPORTS),
    ], template)
    for old in SUPERSEDED:
        if (NB_DIR / old).exists():
            (NB_DIR / old).unlink()
            print("removed superseded", old)


if __name__ == "__main__":
    main()

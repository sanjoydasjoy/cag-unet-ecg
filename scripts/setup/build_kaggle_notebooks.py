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
TAIL_EPOCHS = 10  # final low-LR phase after early stopping
WORKERS = 3  # Kaggle GPU machines have 4 CPUs
HOURS_PROPOSED = 4.2  # 2 runs per notebook: fits a 10 h weekly quota with setup and validation
HOURS_BASELINE = 2.6  # 4 runs per notebook
INPUTS_TRAIN = "Inputs: `ecg-thesis-code` (latest version) and your PTB-XL dataset. Settings: GPU T4 x2, Internet On."

CODE_GLOB = 'code_src = [Path(p).parent for p in glob.glob("/kaggle/input/**/ecg_thesis/src", recursive=True)]' + NL
CODE_PICK = (
    CODE_GLOB
    + "# Use ONLY the ecg-thesis-code dataset: notebook outputs added as inputs carry older copies of the code." + NL
    + 'code_src = [p for p in code_src if "ecg-thesis-code" in str(p)]' + NL
)

PIP_OLD = 'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wfdb", "neurokit2", "scikit-learn"], check=True)' + NL
PIP_NEW = '''import importlib.util
missing = [pkg for pkg, mod in (("wfdb", "wfdb"), ("neurokit2", "neurokit2"), ("scikit-learn", "sklearn"))
           if importlib.util.find_spec(mod) is None]
if missing:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--retries", "1", "--timeout", "15", *missing])
    assert r.returncode == 0, (f"Could not install {missing}: the notebook has NO INTERNET. Settings panel -> Internet: On "
                               "(needs a phone-verified Kaggle account), then Save Version again. Stopped before using GPU time.")
print("packages ok")
'''

CODE_CHECK = """for _script in ("scripts/pipeline/train_baseline.py", "scripts/pipeline/train_stage2_to_stage7.py"):
    assert "--anneal-epochs" in (WORK / _script).read_text(), (
        "The ecg-thesis-code dataset is an OLD version (no --anneal-epochs). Upload the newest ecg_thesis_kaggle_bundle.zip as a "
        "new version of the dataset, then in this notebook's Input panel pick that latest version. Stopped before using GPU time.")
"""

ADOPT = '''
# Continue unfinished runs: if the OUTPUT of an earlier notebook is added as an input, take its checkpoint of this run.
import shutil, json, glob
from pathlib import Path
def adopt_previous(run_id):
    dst = Path(RUNS) / run_id
    if (dst / "last_model.pt").exists() or (dst / "run_summary.json").exists():
        return
    for src in sorted(glob.glob(f"/kaggle/input/**/{run_id}/last_model.pt", recursive=True)):
        src_dir = Path(src).parent
        done = src_dir / "run_summary.json"
        if done.exists() and json.load(open(done)).get("converged"):
            print("converged in an earlier notebook, not continued:", run_id)
            return
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("last_model.pt", "best_model.pt", "run_config.json"):
            if (src_dir / name).exists():
                shutil.copy(src_dir / name, dst / name)
        print("continuing from the earlier notebook:", run_id)
        return
'''

SUMMARY = '''
# Summary of the runs in this notebook (also in each runs/<run>/run_summary.json)
import json, glob
for f in sorted(glob.glob(f"{RUNS}/*/run_summary.json")):
    d = json.load(open(f))
    print(f"{d['run_id']:40s} epochs={d['epochs_completed']:3d} stop={d['stop_reason']:15s} "
          f"converged={d['converged']} best_epoch={d['best_epoch'] + 1} best_val_rmse_mv={d['best_val_rmse_mv']:.5f}")
'''

PROPOSED_CELL = f'''# Proposed model, train to convergence: early stopping (patience {PATIENCE}), max {MAX_EPOCHS} epochs, fp16, seed 0
BACKBONE, WIDTH = "u1", 128      # U-Net trunk inside the artifact-aware pipeline
{CODE_CHECK}ARM, SEED = "__ARM__", __SEED__
RUNGS = __RUNGS__
RUNS = "/kaggle/working/runs"
__ADOPT__
LADDER = {{"R0": ("m0", False), "R1": ("m0", True), "R2": ("m1", True), "R3": ("m2", True)}}
for rung in RUNGS:
    variant, rel = LADDER[rung]
    run_id = f"{{variant}}{{'_rel' if rel else ''}}_{{ARM}}_{{BACKBONE}}_w{{WIDTH}}{TAG}s{{SEED}}"
    run_dir = f"{{RUNS}}/{{run_id}}"
    adopt_previous(run_id)
    summary, last = f"{{run_dir}}/run_summary.json", f"{{run_dir}}/last_model.pt"
    stop = json.load(open(summary))["stop_reason"] if os.path.exists(summary) else None
    if stop == "anneal_tail":
        print("already finished, skipping:", run_id)
        continue
    base = [sys.executable, "-u", "scripts/pipeline/train_stage2_to_stage7.py",
            "--model-variant", variant, "--mode", ARM, "--backbone", BACKBONE, "--d-model", str(WIDTH),
            "--epochs", "{MAX_EPOCHS}", "--early-stop-patience", "{PATIENCE}", "--schedule", "plateau",
            "--max-hours", "{HOURS_PROPOSED}", "--batch-size", "8", "--num-workers", "{WORKERS}",
            "--base-seed", str(SEED), "--amp", "--output-dir", RUNS, "--run-id", run_id,
            "--verbose-steps", "--log-every-n-steps", "100"]   # progress line with s/step and ETA every 100 steps
    if rel:
        base.append("--reliability-head")
    if stop in (None, "time_budget"):          # phase 1: train until early stopping
        cmd = list(base)
        if os.path.exists(last):
            cmd += ["--resume", last]
            print("resuming:", run_id)
        run_live(cmd)
        stop = json.load(open(summary))["stop_reason"]
    if stop in ("early_stopping", "max_epochs"):  # phase 2: final low-LR tail
        run_live(base + ["--anneal-epochs", "{TAIL_EPOCHS}", "--resume", last])
''' + SUMMARY

BASELINES_CELL = f'''# Published / control baselines under the SAME protocol (train to convergence, fp16, seed 0)
{CODE_CHECK}ARMS = __ARMS__
MODELS = __MODELS__
SEED = __SEED__
RUNS = "/kaggle/working/runs"
__ADOPT__
for arm in ARMS:
    for model in MODELS:
        run_id = f"{{model}}_{{arm}}{TAG}s{{SEED}}"
        run_dir = f"{{RUNS}}/{{run_id}}"
        adopt_previous(run_id)
        summary, last = f"{{run_dir}}/run_summary.json", f"{{run_dir}}/last_model.pt"
        stop = json.load(open(summary))["stop_reason"] if os.path.exists(summary) else None
        if stop == "anneal_tail":
            print("already finished, skipping:", run_id)
            continue
        base = [sys.executable, "-u", "scripts/pipeline/train_baseline.py", "--model", model, "--mode", arm,
                "--epochs", "{MAX_EPOCHS}", "--early-stop-patience", "{PATIENCE}", "--max-hours", "{HOURS_BASELINE}",
                "--batch-size", "8", "--num-workers", "{WORKERS}", "--base-seed", str(SEED), "--amp",
                "--output-dir", RUNS, "--run-id", run_id]
        if stop in (None, "time_budget"):          # phase 1: train until early stopping
            cmd = list(base)
            if os.path.exists(last):
                cmd += ["--resume", last]
                print("resuming:", run_id)
            run_live(cmd)
            stop = json.load(open(summary))["stop_reason"]
        if stop in ("early_stopping", "max_epochs"):  # phase 2: final low-LR tail
            run_live(base + ["--anneal-epochs", "{TAIL_EPOCHS}", "--resume", last])
''' + SUMMARY

SPEED_CELL = '''# Speed check: electrode arm, batch 8, fp16, 3 data workers (same as training). Report: /kaggle/working/speed/report.txt
run_live([sys.executable, "-u", "scripts/experiments/profile_speed.py", "--mode", "electrode", "--workers", "3",
          "--steps", "30", "--out", "/kaggle/working/speed/report.txt"])
print(open("/kaggle/working/speed/report.txt").read())
'''

TAIL_CELL = '''# Final low-learning-rate phase for runs that early-stopped while the LR was still high.
# Takes last_model.pt of each run from the OUTPUT of the earlier notebook (added as an input) and trains TAIL_EPOCHS more
# epochs with a cosine LR decay to 1 % of the current LR; the best-validation checkpoint over the whole run is kept.
import glob, json, shutil
from pathlib import Path
for _script in ("scripts/pipeline/train_baseline.py", "scripts/pipeline/train_stage2_to_stage7.py"):
    assert "--anneal-epochs" in (WORK / _script).read_text(), (
        "The ecg-thesis-code dataset is an OLD version (no --anneal-epochs). Upload the newest ecg_thesis_kaggle_bundle.zip as a "
        "new version of the dataset, then in this notebook's Input panel pick that latest version. Stopped before using GPU time.")
RUNS = "/kaggle/working/runs"
TAIL_EPOCHS = __TAIL__
RUN_IDS = __IDS__
for run_id in RUN_IDS:
    found = sorted(glob.glob(f"/kaggle/input/**/{run_id}/last_model.pt", recursive=True))
    if not found:
        print("Inputs found under /kaggle/input:")
        for d in sorted(glob.glob("/kaggle/input/*")) + sorted(glob.glob("/kaggle/input/*/*")):
            print("  ", d)
        print("checkpoint files seen:", sorted(glob.glob("/kaggle/input/**/*.pt", recursive=True))[:12])
    assert found, (f"No last_model.pt of {run_id} in the inputs: add the OUTPUT of kaggle_conv_electrode_core "
                   "(Add Input -> Your Work -> Notebooks -> kaggle_conv_electrode_core), or a dataset that contains its runs folder.")
    src = Path(found[0]).parent
    dst = Path(RUNS) / run_id
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("last_model.pt", "best_model.pt", "run_config.json"):
        if (src / name).exists():
            shutil.copy(src / name, dst / name)
    done = json.load(open(src / "run_summary.json")) if (src / "run_summary.json").exists() else {}
    print(run_id, "| earlier run:", done.get("epochs_completed"), "epochs, best val RMSE", done.get("best_val_rmse_mv"))
    variant = "m2" if run_id.startswith("m2") else "m0"
    cmd = [sys.executable, "-u", "scripts/pipeline/train_stage2_to_stage7.py",
           "--model-variant", variant, "--mode", "__ARM__", "--backbone", "u1", "--d-model", "128",
           "--epochs", "40", "--early-stop-patience", "5", "--schedule", "plateau", "--anneal-epochs", str(TAIL_EPOCHS),
           "--max-hours", "2.0", "--batch-size", "8", "--num-workers", "3", "--base-seed", "0", "--amp",
           "--output-dir", RUNS, "--run-id", run_id, "--verbose-steps", "--log-every-n-steps", "100",
           "--resume", str(dst / "last_model.pt")]
    if variant == "m2":
        cmd.append("--reliability-head")
    run_live(cmd)
''' + SUMMARY

TAIL_BASELINE_CELL = '''# Final low-LR tail for the electrode-arm baselines (same rule as the proposed models)
import glob, json, shutil
from pathlib import Path
for _script in ("scripts/pipeline/train_baseline.py", "scripts/pipeline/train_stage2_to_stage7.py"):
    assert "--anneal-epochs" in (WORK / _script).read_text(), (
        "The ecg-thesis-code dataset is an OLD version (no --anneal-epochs). Upload the newest ecg_thesis_kaggle_bundle.zip as a "
        "new version of the dataset, then in this notebook's Input panel pick that latest version. Stopped before using GPU time.")
RUNS = "/kaggle/working/runs"
for model, arm in __PAIRS__:
    run_id = f"{model}_{arm}_conv_s0"
    found = sorted(glob.glob(f"/kaggle/input/**/{run_id}/last_model.pt", recursive=True))
    if not found:
        print("Datasets attached:", sorted(glob.glob("/kaggle/input/*/*/*")) + sorted(glob.glob("/kaggle/input/*/*")))
        print("checkpoint files seen:", sorted(glob.glob("/kaggle/input/**/*.pt", recursive=True))[:12])
    assert found, (f"No last_model.pt of {run_id} in the inputs. In this notebook's Input panel add the dataset "
                   "__DATASET__ (a checkpoint dataset); it must be listed next to "
                   "ecg-thesis-code and PTB-XL. Stopped before using GPU time.")
    src = Path(found[0]).parent
    dst = Path(RUNS) / run_id
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("last_model.pt", "best_model.pt", "run_config.json"):
        if (src / name).exists():
            shutil.copy(src / name, dst / name)
    print(run_id, "| earlier run:", json.load(open(src / "run_summary.json")).get("epochs_completed"), "epochs")
    run_live([sys.executable, "-u", "scripts/pipeline/train_baseline.py", "--model", model, "--mode", arm,
              "--epochs", "40", "--early-stop-patience", "5", "--anneal-epochs", "10", "--max-hours", "2.0",
              "--batch-size", "8", "--num-workers", "3", "--base-seed", "0", "--amp", "--output-dir", RUNS,
              "--run-id", run_id, "--resume", str(dst / "last_model.pt")])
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
import threading
def run_logged(cmd, log, minutes):
    timed_out = []
    with open(EVAL / log, "w") as f:   # every line goes to the file AND the notebook log (visible progress)
        p = subprocess.Popen(cmd, cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        killer = threading.Timer(minutes * 60, lambda: (timed_out.append(1), p.kill()))
        killer.start()
        for line in p.stdout:
            f.write(line); f.flush()
            print(line, end="", flush=True)
        code_ = p.wait()
        killer.cancel()
    if timed_out:
        print(log, f"TIMEOUT after {{minutes}} min: continuing with the partial file")
    elif code_ != 0:
        print(log, "FAILED, exit code", code_)
    else:
        print(log, "finished")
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
# 6. Extra (exploratory) analyses: robust per-record comparison, real-noise paired differences, reliability AUROC per lead
if (EVAL / "cross_val.csv").exists() and (EVAL / "real_dev.csv").exists():
    r = subprocess.run([sys.executable, "scripts/experiments/analyze_extra.py", "--cross", str(EVAL / "cross_val.csv"),
                        "--real", str(EVAL / "real_dev.csv"), "--out", str(EVAL / "report_extra.md")],
                       cwd=WORK, env=env, capture_output=True, text=True)
    print(r.stdout[-500:]); print(r.stderr[-1500:])
'''

EVAL_DEFS = EVAL_CROSS.split("run_logged([sys.executable", 1)[0]  # env, EVAL folder and run_logged only (shared by the test notebook)

DS_TRAIN = """# 6. Downstream classification (work plan 6.3): train the frozen classifier once, on CLEAN PTB-XL only. Log: eval/classifier.log
run_logged([sys.executable, "-u", "scripts/experiments/train_downstream_classifier.py", "--out", "/kaggle/working/downstream"],
           "classifier.log", 45)
CLF = "/kaggle/working/downstream/classifier.pt"
"""

DS_LOAD = """# 6. The frozen classifier is the SAME file that kaggle_eval_all trained (it ships inside ecg-checkpoints-final); no retraining
import glob
found = sorted(glob.glob("/kaggle/input/**/classifier.pt", recursive=True))
assert len(found) == 1, f"Expected exactly one classifier.pt in the inputs, found {found}. Stopped before touching the test data."
CLF = found[0]
print("classifier:", CLF)
"""

DS_EVAL = """# 7. The classifier on clean / noisy / denoised signals of every checkpoint (simulated arms and real noise). Logs: eval/ds_*.log
run_logged([sys.executable, "-u", "scripts/experiments/eval_downstream.py", "--mode", "synthetic", "--split", "__SPLIT__",
            "--classifier", CLF, "--runs-root", "/kaggle/input", "--require-tag", "__TAG__", "--max-minutes", "110",
            "--out", str(EVAL / "downstream___SPLIT__.csv")], "ds_synthetic.log", 130)
run_logged([sys.executable, "-u", "scripts/experiments/eval_downstream.py", "--mode", "real", "--split", "__REAL__",
            "--classifier", CLF, "--runs-root", "/kaggle/input", "--require-tag", "__TAG__", "--max-records", "__MAXREC__",
            "--max-minutes", "60", "--out", str(EVAL / "downstream_real.csv")], "ds_real.log", 80)
"""

DS_REPORT = """# 8. Downstream report: eval/report_downstream.md
csvs = [str(EVAL / n) for n in ("downstream___SPLIT__.csv", "downstream_real.csv") if (EVAL / n).exists()]
if csvs:
    r = subprocess.run([sys.executable, "scripts/experiments/analyze_downstream.py", "--csv", *csvs,
                        "--out", str(EVAL / "report_downstream.md")], cwd=WORK, env=env, capture_output=True, text=True)
    print(r.stdout[-800:]); print(r.stderr[-1500:])
    print((EVAL / "report_downstream.md").read_text()[:6000] if (EVAL / "report_downstream.md").exists() else "no report")
"""


def ds_cells(split: str, real: str, max_rec: str, test: bool) -> list[str]:
    fill = lambda s: (s.replace("__SPLIT__", split).replace("__REAL__", real).replace("__MAXREC__", max_rec)
                      .replace("__TAG__", TAG))
    return [DS_LOAD if test else DS_TRAIN, fill(DS_EVAL), fill(DS_REPORT)]


TEST_GUARD = """# 0. Guard: the test splits are evaluated ONCE, and only after the analysis plan in docs/CONFIRMATORY_PLAN.md is approved
plan = (WORK / "docs" / "CONFIRMATORY_PLAN.md").read_text(encoding="utf-8")
import re as _re
assert _re.search(r"^STATUS: APPROVED", plan, _re.M), (
    "docs/CONFIRMATORY_PLAN.md in the ecg-thesis-code dataset is not approved (a line must start with 'STATUS: APPROVED'). "
    "Stopped before touching the test data. Upload the newest ecg_thesis_kaggle_bundle.zip as a new dataset version and pick it as input.")
import hashlib, json, glob
print("confirmatory plan sha256:", hashlib.sha256(plan.encode()).hexdigest()[:16])
ck = sorted(glob.glob("/kaggle/input/**/best_model.pt", recursive=True))
print(len(ck), "best_model.pt found")
assert len(ck) >= 10, "ecg-checkpoints-final is not attached (expected the best checkpoints of all final runs)."
assert glob.glob("/kaggle/input/**/classifier.pt", recursive=True), (
    "classifier.pt is missing: ecg-checkpoints-final must be the version that includes the classifier trained by kaggle_eval_all.")
"""

TEST_MANIFEST = """# 9. Manifest of exactly what was evaluated (checkpoint hashes, plan hash) for the paper's reproducibility statement
import hashlib, json, glob
man = {"plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
       "checkpoints": {Path(f).parent.name: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in sorted(glob.glob("/kaggle/input/**/best_model.pt", recursive=True))
                       if "__TAG__" in Path(f).parent.name}}
(EVAL / "test_manifest.json").write_text(json.dumps(man, indent=2))
print(len(man["checkpoints"]), "checkpoints recorded in eval/test_manifest.json")
""".replace("__TAG__", TAG)

TEST_CROSS_CALL = f"""# 3. Simulated-noise evaluation on the TEST split (clean_test). Log: eval/cross.log
run_logged([sys.executable, "-u", "scripts/experiments/eval_cross_arm.py", "--runs-root", "/kaggle/input", "--require-tag", "{TAG}",
            "--split", "test", "--batch-size", "8", "--max-minutes", "200", "--out", str(EVAL / "cross_test.csv")], "cross.log", 220)
"""

TEST_REAL_CALL = f"""# 4. Real-noise evaluation on the TEST split (realnoise_test, all records). Log: eval/real.log
run_logged([sys.executable, "-u", "scripts/experiments/eval_real_noise.py", "--runs-root", "/kaggle/input", "--require-tag", "{TAG}",
            "--split", "realnoise_test", "--max-records", "0", "--batch-size", "8", "--max-minutes", "120",
            "--out", str(EVAL / "real_test.csv")], "real.log", 140)
"""

TEST_REPORTS = EVAL_REPORTS.replace("cross_val.csv", "cross_test.csv").replace("real_dev.csv", "real_test.csv")


ABLATION_CELL = f'''# Simulator component ablation (post hoc, after the confirmatory test).
# U-Net, electrode arm, seed 0, identical protocol; one simulator component removed per run.
{CODE_CHECK}VARIANTS = __VARIANTS__
RUNS = "/kaggle/working/runs"
__ADOPT__
for name, override in VARIANTS:
    run_id = f"unet12_electrode-{{name}}_abl_s0"
    run_dir = f"{{RUNS}}/{{run_id}}"
    adopt_previous(run_id)
    summary, last = f"{{run_dir}}/run_summary.json", f"{{run_dir}}/last_model.pt"
    stop = json.load(open(summary))["stop_reason"] if os.path.exists(summary) else None
    if stop == "anneal_tail":
        print("already finished, skipping:", run_id)
        continue
    base = [sys.executable, "-u", "scripts/pipeline/train_baseline.py", "--model", "unet12", "--mode", "electrode",
            "--epochs", "{MAX_EPOCHS}", "--early-stop-patience", "{PATIENCE}", "--max-hours", "{HOURS_BASELINE}",
            "--batch-size", "8", "--num-workers", "{WORKERS}", "--base-seed", "0", "--amp",
            "--output-dir", RUNS, "--run-id", run_id, "--stage2-override", json.dumps(override)]
    if stop in (None, "time_budget"):
        cmd = list(base)
        if os.path.exists(last):
            cmd += ["--resume", last]
        run_live(cmd)
        stop = json.load(open(summary))["stop_reason"]
    if stop in ("early_stopping", "max_epochs"):
        run_live(base + ["--anneal-epochs", "{TAIL_EPOCHS}", "--resume", last])
''' + SUMMARY

ABLATION_EVAL = """# Evaluate this notebook's runs on the TEST splits (post hoc; the confirmatory test is closed). Logs: eval/*.log
import subprocess, sys, time
from pathlib import Path
EVAL = Path("/kaggle/working/eval"); EVAL.mkdir(parents=True, exist_ok=True)
def run_logged(cmd, log, minutes):
    with open(EVAL / log, "w") as fh:
        p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=60 * minutes)
    print(log, "exit", p.returncode)
run_logged([sys.executable, "-u", "scripts/experiments/eval_cross_arm.py", "--runs-root", "/kaggle/working/runs", "--require-tag", "_abl_",
            "--split", "test", "--arms", "electrode", "baseline", "--batch-size", "8", "--max-minutes", "90", "--out", str(EVAL / "abl_cross_test.csv")], "abl_cross.log", 100)
run_logged([sys.executable, "-u", "scripts/experiments/eval_real_noise.py", "--runs-root", "/kaggle/working/runs", "--require-tag", "_abl_",
            "--split", "realnoise_test", "--max-records", "0", "--batch-size", "8", "--max-minutes", "60",
            "--out", str(EVAL / "abl_real_test.csv")], "abl_real.log", 70)
"""

PROPOSED_NOTEBOOKS = (  # (file, arm, rungs, what, seed): training + final tail in one notebook, about 3.5 GPU hours per run
    ("kaggle_conv_additive.ipynb", "baseline", ["R3", "R0"], "additive NSTDB noise arm", 0),
    ("kaggle_conv_electrode_s1.ipynb", "electrode", ["R3", "R0"], "electrode noise, seed 1", 1),
    ("kaggle_conv_electrode_s2.ipynb", "electrode", ["R3", "R0"], "electrode noise, seed 2", 2),
    ("kaggle_conv_electrode_ablation.ipynb", "electrode", ["R1", "R2"], "ablation rungs on electrode noise (optional)", 0),
    ("kaggle_conv_dipole.ipynb", "dipole", ["R3", "R0"], "dipole noise arm (optional)", 0),
    ("kaggle_conv_mixed.ipynb", "mixed", ["R3", "R0"], "mixed-noise arm (optional)", 0),
)
BASELINE_NOTEBOOKS = (  # (file, arms, models, what, seed)
    ("kaggle_conv_unet_s1.ipynb", ["electrode", "baseline"], ["unet12"], "U-Net, seed 1", 1),
    ("kaggle_conv_unet_s2.ipynb", ["electrode", "baseline"], ["unet12"], "U-Net, seed 2", 2),
)
# kaggle_conv_unet_rel_A/B removed with the decision gate.
SUPERSEDED = ("kaggle_conv_tail_electrode.ipynb", "kaggle_conv_tail_baselines_electrode.ipynb",  # their runs are finished
              "kaggle_conv_electrode_core.ipynb", "kaggle_conv_baselines_A.ipynb", "kaggle_conv_baselines_B.ipynb",
              "kaggle_train_baselines_A.ipynb", "kaggle_train_baselines_B.ipynb", "kaggle_train_mixed_proposed.ipynb",
              "kaggle_conv_unet_rel_A.ipynb", "kaggle_conv_unet_rel_B.ipynb")


def _code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


RUNNER_WATCHDOG = """# 5a. Runner with a watchdog: kills a stuck command instead of burning GPU quota
import subprocess, sys, os, threading, time

env = {**os.environ, "PYTHONPATH": str(WORK / "src")}
STALL_MIN = 30       # training prints a progress line every 100 steps (1-2 min); 30 min of silence = stuck (hang), not slow
CMD_HOURS = 5.0      # hard wall-clock cap per command (the training time budget is 4.2 h per run)

def run_live(cmd):
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    last = [time.time()]
    t_start = time.time()
    why = []
    def watch():
        while p.poll() is None:
            time.sleep(30)
            if time.time() - last[0] > STALL_MIN * 60:
                why.append(f"no output for {STALL_MIN} min (hang)")
            elif time.time() - t_start > CMD_HOURS * 3600:
                why.append(f"wall-clock cap of {CMD_HOURS} h")
            if why:
                print("WATCHDOG: killing the command:", why[0], flush=True)
                p.kill()
                return
    threading.Thread(target=watch, daemon=True).start()
    for line in p.stdout:
        last[0] = time.time()
        print(line, end="", flush=True)
    code_ = p.wait()
    assert not why, "stopped by the watchdog: " + why[0] + " (checkpoints so far are kept; continue with a new notebook run)"
    assert code_ == 0, f"command failed with exit code {code_}"
"""


# Session settings Kaggle reads from an imported notebook (GPU + Internet on); if the importer ignores them, set them in the side panel.
KAGGLE_META = {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True, "language": "python", "sourceType": "notebook"}


# The first epoch of every notebook read PTB-XL cold from Kaggle disk (0.9 s/step, 18-33 min instead of 5). Reading all 500 Hz
# record files once, in parallel, fills the page cache so training starts at full speed.
WARM_CACHE = """
import time as _t
_t0 = _t.time()
try:
    _r = subprocess.run(f"find '{PTBXL}/records500' -name '*.dat' | xargs -P 8 -n 64 cat > /dev/null", shell=True, timeout=1500)
    print(f"PTB-XL files read into cache in {_t.time() - _t0:.0f} s (exit {_r.returncode})")
except Exception as _e:  # the warm-up only saves time; never stop a run because of it
    print("cache warm-up skipped:", type(_e).__name__)
"""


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
    if PIP_OLD not in src:
        raise RuntimeError("Setup cell changed: cannot apply the package-install check")
    return nb, _code(src.replace(PIP_OLD, PIP_NEW) + WARM_CACHE), _code(RUNNER_WATCHDOG)


def write(name: str, cells: list[dict], template: dict) -> None:
    for c in cells:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), name, "exec")  # never ship a cell with a syntax error
    (NB_DIR / name).write_text(json.dumps({**template, "metadata": {**template.get("metadata", {}), "kaggle": KAGGLE_META}, "cells": cells}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", name)


def main() -> None:
    template, setup, runner = _template_cells()
    for name, arm, rungs, what, seed in PROPOSED_NOTEBOOKS:
        cell = (PROPOSED_CELL.replace("__ARM__", arm).replace("__RUNGS__", json.dumps(rungs)).replace("__ADOPT__", ADOPT)
                .replace("__SEED__", str(seed)))
        write(name, [
            _md(f"# Proposed model {' and '.join(rungs)}: {what}" + PARA
                + f"Train until early stopping (max {MAX_EPOCHS} epochs), then the final {TAIL_EPOCHS}-epoch low-LR tail, in this one notebook; about 3.5 GPU hours per run. "
                + f"Run as **Save & Run All (Commit)**. {INPUTS_TRAIN}"),
            setup, runner, _code(cell),
        ], template)
    for name, arms, models, what, seed in BASELINE_NOTEBOOKS:
        write(name, [
            _md(f"# {what} on the {' and '.join(arms)} arms" + PARA
                + f"Same data, noise, normalization and convergence rule as the proposed model (at most {HOURS_BASELINE} h "
                + f"per run, {len(arms) * len(models)} runs). Run as **Save & Run All (Commit)**. {INPUTS_TRAIN}"),
            setup, runner, _code(BASELINES_CELL.replace("__ARMS__", json.dumps(arms)).replace("__MODELS__", json.dumps(models)).replace("__ADOPT__", ADOPT).replace("__SEED__", str(seed))),
        ], template)
    write("kaggle_conv_tail_electrode.ipynb", [
        _md("# Final low-learning-rate phase: R3 and R0 on electrode-physics noise" + PARA
            + "Both runs of `kaggle_conv_electrode_core` early-stopped after only one learning-rate halving, with a noisy "
            "validation curve. This notebook continues each run for 10 more epochs with a cosine learning-rate decay "
            "(about 50 min per run). **Add the OUTPUT of `kaggle_conv_electrode_core` as an input** (Add Input -> Your Work -> "
            "Notebooks) next to `ecg-thesis-code` and PTB-XL. Run as **Save & Run All (Commit)**. Settings: GPU T4 x2, Internet On."),
        setup, runner, _code(TAIL_CELL.replace("__TAIL__", "10").replace("__ARM__", "electrode").replace(
            "__IDS__", json.dumps(["m2_rel_electrode_u1_w128_conv_s0", "m0_electrode_u1_w128_conv_s0"]))),
    ], template)
    write("kaggle_conv_tail_baselines_electrode.ipynb", [
        _md("# Final low-learning-rate phase: U-Net and CBAM-DAE on electrode-physics noise" + PARA
            + "The proposed models got a 10-epoch cosine learning-rate tail (`kaggle_conv_tail_electrode`); the baselines get the "
            "identical rule so the comparison is fair. Add the dataset with the earlier baseline runs (`ecg-checkpoints-baselines-b`, "
            "built from the output of `kaggle_conv_baselines_B`) next to `ecg-thesis-code` and PTB-XL. About 50 min per run. "
            "Run as **Save & Run All (Commit)**. Settings: GPU T4 x2, Internet On."),
        setup, runner, _code(TAIL_BASELINE_CELL.replace("__PAIRS__", '[("unet12", "electrode"), ("cbam_dae", "electrode")]').replace("__DATASET__", "ecg-checkpoints-baselines-b")),
    ], template)
    for model, nice in (("unet12", "U-Net"), ("cbam_dae", "CBAM-DAE")):
        pairs = json.dumps([[model, arm] for arm in ("baseline", "dipole", "mixed")])
        write(f"kaggle_conv_tail_{model}_other_arms.ipynb", [
            _md(f"# Final low-learning-rate phase: {nice} on the additive, dipole and mixed arms" + PARA
                + "Same 10-epoch cosine tail the proposed models and the electrode-arm baselines already got. "
                "Needed so that the additive-trained baseline, the comparator of the real-noise question, is fully converged. "
                "Add the dataset `ecg-checkpoints-tailsrc` next to `ecg-thesis-code` and PTB-XL. About 3 GPU hours. "
                "Run as **Save & Run All (Commit)**. Settings: GPU T4 x2, Internet On."),
            setup, runner, _code(TAIL_BASELINE_CELL.replace("__PAIRS__", pairs).replace("__DATASET__", "ecg-checkpoints-tailsrc")),
        ], template)
    variants = [("nocoupling", {"inter_electrode_coupling": False}), ("nopowerline", {"components": {"powerline": False}}),
                ("nowct", {"wct_propagation": False}), ("noleadoff", {"lead_off": {"enabled": False}})]
    for k, part in enumerate((variants[:2], variants[2:]), 1):
        names = ", ".join(n for n, _ in part)
        write(f"kaggle_abl_components_{k}.ipynb", [
            _md(f"# Simulator component ablation, part {k}: U-Net trained on electrode noise without {names}" + PARA
                + f"Post hoc: run after the confirmatory test. "
                + f"Two runs of about {HOURS_BASELINE} h each, then evaluation on clean_test (electrode and additive noise) and realnoise_test. "
                + f"Compare with `unet12_electrode_conv_s0` (all components) and `unet12_baseline_conv_s0` from the main test. "
                + f"Run as **Save & Run All (Commit)**. {INPUTS_TRAIN}"),
            setup, runner, _code(ABLATION_CELL.replace("__VARIANTS__", repr(part)).replace("__ADOPT__", ADOPT)), _code(ABLATION_EVAL),
        ], template)
    write("kaggle_abl_continue_nocoupling.ipynb", [
        _md("# Simulator component ablation: continue the run without inter-electrode coupling" + PARA
            + "The run `unet12_electrode-nocoupling_abl_s0` of `kaggle_abl_components_1` stopped at its time budget (28 epochs, no low-LR tail). "
            + "**Add the OUTPUT of `kaggle_abl_components_1` as an input** (Add Input -> Your Work -> Notebooks) next to `ecg-thesis-code` and PTB-XL. "
            + "This notebook resumes that run from its last checkpoint, finishes it with the low-LR tail, and evaluates it on the test splits. "
            + "About 2-3 GPU hours. Run as **Save & Run All (Commit)**. Settings: GPU T4 x2, Internet On."),
        setup, runner, _code(ABLATION_CELL.replace("__VARIANTS__", repr([variants[0]])).replace("__ADOPT__", ADOPT)), _code(ABLATION_EVAL),
    ], template)
    for seed in (1, 2):
        cell = (PROPOSED_CELL.replace("__ARM__", "electrode").replace("__RUNGS__", json.dumps(["R2", "R1"])).replace("__ADOPT__", ADOPT)
                .replace("__SEED__", str(seed)))
        ev = (ABLATION_EVAL.replace('"_abl_"', f'"_conv_s{seed}"').replace("abl_cross_test.csv", f"ladder_s{seed}_cross_test.csv")
              .replace("abl_real_test.csv", f"ladder_s{seed}_real_test.csv").replace('"--arms", "electrode", "baseline", ', '"--arms", "electrode", '))
        write(f"kaggle_ladder_s{seed}.ipynb", [
            _md(f"# Ablation ladder R1 and R2, electrode noise, seed {seed} (post hoc)" + PARA
                + "R3 and R0 already have seeds 0-2; R1 and R2 only seed 0, so the ladder (does feeding the corruption estimate help? "
                + "does FiLM add over concatenation?) is not established. Two runs of about 3.5 GPU h, then evaluation of these runs on "
                + f"clean_test (electrode noise) and realnoise_test, labelled post hoc. Run as **Save & Run All (Commit)**. {INPUTS_TRAIN}"),
            setup, runner, _code(cell), _code(ev),
        ], template)
    write("kaggle_speed_check.ipynb", [
        _md("# Speed check of the proposed model (about 15 minutes of GPU)" + PARA
            + "Measures where a training step of R0 and R3 spends its time (data, forward, backward), with and without "
            "deterministic algorithms, the top GPU operations, and the attention kernel alone. Trains and saves nothing "
            "except `speed/report.txt`. Run as **Save & Run All (Commit)**. " + INPUTS_TRAIN),
        setup, runner, _code(SPEED_CELL),
    ], template)
    write("kaggle_eval_all.ipynb", [
        _md("# Full evaluation: every train-to-convergence checkpoint, synthetic cross-noise + real noise" + PARA
            + "Run as **Save & Run All (Commit)**. Expected about 2.5 GPU hours (cross-noise, real noise, then the frozen-classifier evaluation; every step has a hard time cap). Inputs: "
            "`ecg-thesis-code` (latest version), your PTB-XL dataset and the dataset `ecg-checkpoints-final` (the best "
            "checkpoint of every final run, built from the training outputs). Only runs named with `" + TAG + "` are evaluated. "
            "Internet On is needed for the PTB-XL+ tables. Settings: GPU T4 x2." + PARA
            + "Results in the Output tab: `eval/report_cross.md`, `report_real.md`, `report_extra.md` (with the confirmatory table), `report_downstream.md`, the per-record CSVs and logs."),
        setup, _code(EVAL_PTBXL_PLUS), _code(EVAL_CROSS), _code(EVAL_REAL), _code(EVAL_REPORTS),
        *[_code(c) for c in ds_cells("val", "realnoise_dev", "1000", False)],
    ], template)
    write("kaggle_eval_test.ipynb", [
        _md("# FINAL TEST RUN: run once, after the confirmatory plan is approved" + PARA
            + "Evaluates every `" + TAG + "` checkpoint on the TEST splits (`clean_test`, `realnoise_test`) exactly as fixed in "
            "`docs/CONFIRMATORY_PLAN.md`; the notebook refuses to start unless that file says `STATUS: APPROVED`. Do not run it for "
            "debugging and do not change anything after seeing its output (a crashed run is repeated unchanged). Inputs: "
            "`ecg-thesis-code` (the version built after approval), your PTB-XL dataset and `ecg-checkpoints-final`. "
            "The frozen classifier comes from that dataset too; it is not retrained. Settings: GPU T4 x2, Internet On. Expected about 2 GPU hours." + PARA
            + "Results in the Output tab: `eval/report_cross.md`, `report_real.md`, `report_extra.md` (with the confirmatory table), "
            "`report_downstream.md`, `test_manifest.json`, the per-record CSVs and logs."),
        setup, _code(TEST_GUARD), _code(EVAL_PTBXL_PLUS), _code(EVAL_DEFS), _code(TEST_MANIFEST), _code(TEST_CROSS_CALL),
        _code(TEST_REAL_CALL), _code(TEST_REPORTS),
        *[_code(c) for c in ds_cells("test", "realnoise_test", "0", True)],
    ], template)
    for old in SUPERSEDED:
        if (NB_DIR / old).exists():
            (NB_DIR / old).unlink()
            print("removed superseded", old)


if __name__ == "__main__":
    main()

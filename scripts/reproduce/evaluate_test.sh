#!/usr/bin/env bash
# Regenerate the test-split result files from the released weights (PTB-XL and a GPU), then the hypothesis reports.
# New files go to outputs/eval; the files used in the paper stay in results/.
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS=${RUNS:-checkpoints/runs}
CLASSIFIER=${CLASSIFIER:-checkpoints/downstream/classifier.pt}
OUT=${OUT:-outputs/eval}

python -u scripts/evaluate/eval_cross_arm.py --runs-root "$RUNS" --split test --out "$OUT/cross_test.csv"
python -u scripts/evaluate/eval_real_noise.py --runs-root "$RUNS" --split realnoise_test --max-records 0 \
    --out "$OUT/real_test.csv"
python -u scripts/evaluate/eval_downstream.py --mode synthetic --split test --classifier "$CLASSIFIER" --runs-root "$RUNS" \
    --out "$OUT/downstream_test.csv"
python -u scripts/evaluate/eval_downstream.py --mode real --split realnoise_test --classifier "$CLASSIFIER" \
    --runs-root "$RUNS" --out "$OUT/downstream_real.csv"

python scripts/analysis/analyze_extra.py --cross "$OUT/cross_test.csv" --real "$OUT/real_test.csv" \
    --out "$OUT/report_hypotheses.md"
python scripts/analysis/analyze_downstream.py --csv "$OUT/downstream_test.csv" "$OUT/downstream_real.csv" \
    --out "$OUT/report_downstream.md"

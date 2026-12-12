#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
scripts/reproduce-sciplex3.sh
for seed in 20261212 20261213 20261214 20261215 20261216; do
    scripts/reproduce-sciplex3.sh --seed "$seed" --out "runs/sensitivity/$seed"
done
for target in A549 K562 MCF7; do
    scripts/reproduce-sciplex3.sh --holdout-context "$target" --out "runs/leave-context-out/$target"
done
PYTHONPATH=. python scripts/summarize-validation.py

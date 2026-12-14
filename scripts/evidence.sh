#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
if [[ ${1:-} == --fit ]]; then
    python -m cellshift.sensitivity
    python -m cellshift.transfer_check
    python -m cellshift.detection
    python -m cellshift.paired
fi
python -m unittest discover -s tests
python scripts/evidence.py
python scripts/paired-report.py
python scripts/verify-research.py

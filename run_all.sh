#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/data}"
RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/results}"
WORKERS="${WORKERS:-4}"

cd "${ROOT_DIR}"

echo "[1/5] Running standalone unit and invariance tests..."
pytest -q tests/test_ceiling_invariants.py

echo "[2/5] Preprocessing and verifying repertoire indices..."
python3 scripts/01_preprocess.py --data-dir "${DATA_DIR}" --results-dir "${RESULTS_DIR}" --workers "${WORKERS}"

echo "[3/5] Running multi-cohort CeilingDeconv, depth-transition, and theory analyses..."
python3 scripts/02_analyze.py --data-dir "${DATA_DIR}" --results-dir "${RESULTS_DIR}" --workers "${WORKERS}"

echo "[4/5] Generating publication figures and summary tables..."
python3 scripts/03_make_figures_tables.py --data-dir "${DATA_DIR}" --results-dir "${RESULTS_DIR}"

echo "[5/5] Running full verification suite..."
RESULTS_DIR="${RESULTS_DIR}" DATA_DIR="${DATA_DIR}" pytest -v tests/

echo "Pipeline finished cleanly. Outputs in ${RESULTS_DIR}"

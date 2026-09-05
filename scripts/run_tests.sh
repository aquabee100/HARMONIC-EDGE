#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$ROOT/core/source:$ROOT/fit_iotlab"
python -m pytest "$ROOT/core/source/tests" -q
python -m pytest "$ROOT/fit_iotlab/tests" -q

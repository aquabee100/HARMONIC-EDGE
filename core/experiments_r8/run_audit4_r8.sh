#!/usr/bin/env bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONHASHSEED=0
python -u r8_routing_baselines.py
python -u r8_certificate_audit.py
python -u r8_robust_diagnose.py
python -u r8_robust_fallback.py
python -u r8_robust_correlated.py
python -u r8_search_solvers.py
python -u r8_certificate_followup.py
python -u r8_certificate_optimum_J.py
python -u r8_robust_simultaneous.py
python -u r8_recovery_policy.py
python -u r8_make_tables.py > ../generated_outputs/r8/R8_TABLES.md

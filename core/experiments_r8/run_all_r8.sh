#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONHASHSEED=0
OUT="$HERE/../generated_outputs/r8"; mkdir -p "$OUT"
NS3_BIN="${1:?usage: $0 NS3_BIN}"
py() { python -u "$@"; }
{
  echo "date: $(date -Is)"; echo "host: $(uname -a)"
  python --version; python -m pip freeze 2>/dev/null | grep -Ei 'numpy|scipy|pandas|networkx|hses|cvxpy|clarabel' || true
} > "$OUT/environment.txt"

py r8_complexity_timing.py --seeds 600 601 602 603 604 --repeats 5
py r8_complexity_timing.py --scales G225 --seeds 600 601 602 603 604 --full-cap-edges 1000 --tag g225
py r8_routing_baselines.py
py r8_component_ablation.py --K 4 5 --seeds 8110 8111 8112 8113 8114 8115
py r8_epsilon_sensitivity.py --routing-seeds 600 601 602 603 604 --decision-seeds 8110 8111 8112 8113 8114 8115

py r8_topology_generalization.py --seeds 1 2 3 4 5 6 --out r8_topology_rows_merged.csv
py r8_topology_analyze.py r8_topology_rows_merged.csv
py r8_topology_characterize.py
py r8_search_solvers.py
py r8_certificate_audit.py
py r8_certificate_followup.py
py r8_certificate_optimum_J.py
py r8_fallback_check.py --set audit
py r8_fallback_check.py --set campaign

py r8_robustness.py --part A --grid-seeds 8110 8111 8112 8113 8114 8115 --genind-seeds 1 2 3 4 5 6 --genesis
py r8_recovery_tiers.py
py r8_recovery_policy.py
py r8_ns3_failure.py --binary "$NS3_BIN"
py r8_ns3_failure.py --binary "$NS3_BIN" --model implied --out r8_ns3_failure_rows_implied.csv
py r8_robustness.py --part B --grid-seeds 8110 8111 8112 8113 8114 8115 --genind-seeds 1 2 3 --genesis --draws 100

py r8_robust.py --genesis --design 400 --draws 100 --eps 0.10 --beta 0.01 --out r8_robust_rows.csv
py r8_robust_timing.py
py r8_robust_diagnose.py
py r8_robust_simultaneous.py
py r8_robust_fallback.py
py r8_robust_correlated.py

py r8_make_tables.py > "$OUT/R8_TABLES.md"

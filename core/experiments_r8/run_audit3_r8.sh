#!/usr/bin/env bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
: "${NS3_DIR:?Set NS3_DIR to your ns-3.47 folder}"
export LD_LIBRARY_PATH="$NS3_DIR/build/lib"
NS3_BIN=${NS3_BIN:-$NS3_DIR/build/scratch/ns3.47-harmonic-edge-failure-replay-optimized}
D=../generated_outputs/r8
mkdir -p "$D"
step() { local tag=$1; shift; [[ -f $D/$tag.done ]] && return 0; "$@" && touch $D/$tag.done; }
step tiers python -u r8_recovery_tiers.py
step robust_timing python -u r8_robust_timing.py
step ns3_implied python -u r8_ns3_failure.py --binary "$NS3_BIN" --model implied --out r8_ns3_failure_rows_implied.csv
step g225 python -u r8_complexity_timing.py --scales G225 --seeds 600 601 602 603 604 --full-cap-edges 1000 --tag g225
echo AUDIT3_DONE
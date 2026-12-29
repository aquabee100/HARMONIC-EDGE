#!/usr/bin/env bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
: "${NS3_DIR:?Set NS3_DIR to your ns-3.47 folder}"
export LD_LIBRARY_PATH="$NS3_DIR/build/lib"
NS3_BIN=${NS3_BIN:-$NS3_DIR/build/scratch/ns3.47-harmonic-edge-failure-replay-optimized}
D=../generated_outputs/r8
mkdir -p "$D"
step() { local tag=$1; shift; [[ -f $D/$tag.done ]] && return 0; "$@" && touch $D/$tag.done; }
step topo_genesis python -u r8_topology_generalization.py --families GeNESIS-SWaT GeNESIS-EPIC GeNESIS-SWaT-rings GeNESIS-SWaT-mixed GeNESIS-EPIC-deep GeNESIS-EPIC-wide --out r8_topology_rows_genesis6.csv
step failA python -u r8_robustness.py --part A --grid-seeds 8110 8111 8112 8113 8114 8115 --genind-seeds 1 2 3 4 5 6 --genesis
step ns3 python -u r8_ns3_failure.py --binary "$NS3_BIN"
step congB python -u r8_robustness.py --part B --grid-seeds 8110 8111 8112 8113 8114 8115 --genind-seeds 1 2 3 --genesis --draws 100
step robust python -u r8_robust.py --genesis --design 400 --draws 100 --eps 0.10 --beta 0.01 --out r8_robust_rows.csv
echo FINAL_DONE
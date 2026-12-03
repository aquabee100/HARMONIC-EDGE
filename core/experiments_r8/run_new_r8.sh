#!/usr/bin/env bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
D=../generated_outputs/r8
step() { local tag=$1; shift; [[ -f $D/$tag.done ]] && return 0; "$@" && touch $D/$tag.done; }
step gvar python -u r8_topology_generalization.py --families GeNESIS-SWaT-rings GeNESIS-SWaT-mixed GeNESIS-EPIC-deep GeNESIS-EPIC-wide --out r8_topology_rows_gvar.csv
step robust python -u r8_robust.py --genesis --design 400 --draws 100 --eps 0.10 --beta 0.01 --out r8_robust_rows.csv
echo NEW_DONE

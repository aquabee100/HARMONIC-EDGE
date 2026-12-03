#!/usr/bin/env bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
run() { local out=$1; shift; [[ -f ../generated_outputs/r8/$out.done ]] && return 0
        python -u r8_topology_generalization.py "$@" --out $out.csv && touch ../generated_outputs/r8/$out.done; }
run r8_topology_rows_mesh40b --families Mesh-40 --seeds 3 4 5 6
for s in 1 2 3 4 5 6; do run r8_topology_rows_mesh70_s$s --families Mesh-70 --seeds $s; done
run r8_topology_rows_swat --families GeNESIS-SWaT
run r8_topology_rows_epic --families GeNESIS-EPIC
echo RESUME_DONE

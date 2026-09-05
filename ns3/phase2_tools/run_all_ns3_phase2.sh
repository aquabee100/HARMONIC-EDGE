#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 /path/to/ns-3-dev /path/to/phase2_cases [packetSize]" >&2
  exit 2
fi
NS3_ROOT=$(cd "$1" && pwd)
CASES_ROOT=$(cd "$2" && pwd)
PACKET_SIZE=${3:-1200}

cd "$NS3_ROOT"
while IFS=, read -r case_id scenario_id regime seed method method_label rest; do
  [[ "$case_id" == "case_id" ]] && continue
  echo "[ns-3 phase2] $case_id"
  ./ns3 run "scratch/harmonic-edge-replay --caseDir=${CASES_ROOT}/${case_id} --output=${CASES_ROOT}/${case_id}/edge_results.csv --packetSize=${PACKET_SIZE}"
done < "$CASES_ROOT/manifest.csv"

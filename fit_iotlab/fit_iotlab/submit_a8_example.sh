#!/usr/bin/env bash
set -euo pipefail

SITE="${SITE:-saclay}"
DURATION_MIN="${DURATION_MIN:-120}"
N_A8="${N_A8:-8}"
NAME="${NAME:-harmonic_edge_fit}"

iotlab-experiment submit \
  -n "$NAME" \
  -d "$DURATION_MIN" \
  -l "${N_A8},archi=a8:at86rf231+site=${SITE}"

iotlab-experiment wait
iotlab-experiment get -ni

# HARMONIC-EDGE

HARMONIC-EDGE is a topology-aware industrial edge-offloading framework that
combines engineer-registered multi-link workflow relations, harmonic-coordinate
routing, topology-aware feasibility screening, and Fast/Certified placement
search.

This repository contains the evaluated implementation, software tests,
experiment drivers, frozen result records, figure-generation programs, ns-3
replay material, and FIT IoT-LAB physical-testbed code.

## Repository contents

- `core/` — optimization, routing, placement, baselines, tests, and result records.
- `evaluation/` — figure-generation programs and generated figures.
- `ns3/` — packet-level ns-3 replay source, cases, and analysis.
- `fit_iotlab/` — FIT IoT-LAB harness, wireless firmware, and reliability code.
- `environment/` — dependency and environment records.
- `scripts/` — convenience commands for tests and figure generation.

The internal Python import namespace remains `harmonic_coop` for compatibility
with the evaluated implementation. The public system and repository name is
HARMONIC-EDGE.

## Quick start

Python 3.10 or newer is required.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
./scripts/run_tests.sh
```

The core suite contains 134 software tests. The FIT harness has two additional
unit tests.

## Generate evaluation figures

```bash
./scripts/generate_figures.sh
```

## Revision experiments (R8)

`core/experiments_r8/` contains the experiments added in revision phase: component ablation, end-to-end routing cost, smoothing-parameter
sensitivity, non-grid industrial topologies (GENIND-style, ring-of-rings,
mesh, GeNESIS), competitive solver baselines, certificate audit, failure
recovery, congestion and robust planning. See `core/experiments_r8/README.md`;
frozen outputs are in `core/reference_outputs/r8/`.

## ns-3

The supported replay targets ns-3.47. See `ns3/README.md` for the case export,
build, run, and analysis workflow. Replay execution latency is reported
separately from controller decision time.

## FIT IoT-LAB

See `fit_iotlab/README.md` for the physical-testbed structure. The included
firmware implements the fixed multihop route `17 -> 4 -> 8`. Repository setup
and testing do not initiate any FIT IoT-LAB transmission.

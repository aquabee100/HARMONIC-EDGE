# HARMONIC-EDGE ns-3 validation

This directory contains the independent ns-3 packet replay used to validate the
registered aggregate flows selected by HARMONIC-EDGE.

The frozen comparison covers HARMONIC-EDGE, DATA-MSGA, MH-MT-PCO, TORS, and
Max-Min across nominal, tight, and very-tight-loaded regimes. Execution/replay
latency is kept separate from controller decision time.

## Build with ns-3.47

Copy `ns3/harmonic-edge-replay.cc` into the ns-3 `scratch` directory, then build
ns-3 normally.

## Export and analyze cases

```bash
python python/export_ns3_cases.py --source-root ../core/source --output-dir cases
bash run_all_ns3.sh /path/to/ns-3.47
python python/analyze_ns3_results.py --cases-dir cases --output-dir ns3_analysis
```

`phase2` contains the fixed five-method replay cases and aggregate analysis used
for the final validation. The public release intentionally omits obsolete
controller-decision-inclusive analysis; the supported metrics are replay
execution metrics with decision time reported separately.

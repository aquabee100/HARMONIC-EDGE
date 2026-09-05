# Evaluation and figure generation

This directory contains the plotting programs and generated figures for the
HARMONIC-EDGE evaluation. The plotting programs are intentionally separate from
the experiment drivers in `core`, `ns3`, and `fit_iotlab`.

Generate the complete figure set with:

```bash
python evaluation/figure_generation/generate_all_figures.py
```

The current figure set covers topology-aware screening, exact-search closure,
registered-relation residuals, budgeted Certified operation, ns-3 results, and
FIT IoT-LAB reliability.

`result_data/` contains selected frozen records for the registered-baseline, budgeted Certified, and FIT IoT-LAB headline evaluations.

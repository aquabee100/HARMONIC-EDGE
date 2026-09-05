"""Reporting-logic tests over a HISTORICAL (pre-canonical-response) fixture.

These read `results/r4a8/scaling/`, which carries a PRE_CANONICAL_NOTICE.md.
That is intentional: the tests exercise the reporting/aggregation code, not
the numerical values, so a frozen historical fixture is appropriate. Do NOT
cite any number appearing in that directory.
"""

from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def test_scaling_summary_uses_explicit_estimators():
 p=ROOT/'results/r4a8/scaling/r4a8_scaling_summary.csv'
 if not p.exists(): return
 rows=list(csv.DictReader(p.open()))
 assert len(rows)==4
 required={'n','ratio_of_medians','ratio_of_means','median_paired_ratio','min_paired_ratio','max_paired_ratio'}
 assert required.issubset(rows[0])
 assert all(int(r['n'])==10 for r in rows)

def test_scaling_summary_reconstructs_from_seed_rows():
 p=ROOT/'results/r4a8/scaling/r4a8_scaling_per_seed.csv';q=ROOT/'results/r4a8/scaling/r4a8_scaling_summary.csv'
 if not p.exists() or not q.exists(): return
 rows=list(csv.DictReader(p.open()));summ={r['scale']:r for r in csv.DictReader(q.open())}
 for scale,s in summ.items():
  rr=[r for r in rows if r['scale']==scale];rat=np.array([float(r['paired_solve_ratio']) for r in rr])
  assert np.isclose(float(s['median_paired_ratio']),np.median(rat))
  assert np.isclose(float(s['min_paired_ratio']),rat.min())
  assert np.isclose(float(s['max_paired_ratio']),rat.max())

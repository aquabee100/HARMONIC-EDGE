from __future__ import annotations
import argparse, json
from pathlib import Path
from r6_m5_primary_baselines import run_one

ap=argparse.ArgumentParser()
ap.add_argument('--scale',required=True)
ap.add_argument('--seed',type=int,required=True)
ap.add_argument('--method',required=True)
ap.add_argument('--output',required=True)
a=ap.parse_args()
r=run_one(a.scale,a.seed,a.method)
p=Path(a.output); p.parent.mkdir(parents=True,exist_ok=True)
p.write_text(json.dumps(r,allow_nan=True),encoding='utf-8')
print(a.scale,a.seed,a.method,r['total_base_realised_objective'],r['mean_decision_time_ms'],flush=True)

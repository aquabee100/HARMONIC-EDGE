from __future__ import annotations
import csv,json
from pathlib import Path
from r5a11_primary import run_one

OUT=Path('results/r5a11/r5a11_timing_order_audit.csv')
orders=[('particular','harmonic'),('harmonic','particular')]
rows=[]
for scale in ('N30','N60'):
 for seed in range(5300,5310):
  for order_id,order in enumerate(orders):
   for position,method in enumerate(order,1):
    r=run_one(scale,seed,method)
    rows.append({**r,'order_id':order_id,'order':'>'.join(order),'position':position})
    print(scale,seed,order_id,method,r['mean_decision_time_ms'],flush=True)
with OUT.open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

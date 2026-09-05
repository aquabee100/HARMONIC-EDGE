from __future__ import annotations
import argparse, json
from pathlib import Path
from time import perf_counter
import pandas as pd
from harmonic_coop import DynamicHarmonicOffloadingEngine,harmonic_basis
from harmonic_coop.final_policy import r6_certified_policy_kwargs
from stage3_configs import build_stage3_plant,generate_stage3_tasks,engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment

def run(scale,seed,budget,n_tasks=None):
 p,hot=build_stage3_plant(scale,seed); tasks=generate_stage3_tasks(p,hot,scale,1.2,'high',seed); tasks=tasks if n_tasks is None else tasks[:n_tasks]; H=harmonic_basis(p.cx); kw=engine_kwargs();kw.update(r6_certified_policy_kwargs('harmonic',timeline_mode='execution_only',time_budget_s=budget))
 e=DynamicHarmonicOffloadingEngine(p,solver_mode='harmonic',rng_seed=seed,precomputed_harmonic=H,**kw)
 t=perf_counter();bs=e.run(tasks);return bs,perf_counter()-t

def main():
 require_registered_environment("r6_m5_exact_audit.py")
 ap=argparse.ArgumentParser();ap.add_argument('--scale',required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--output',required=True);ap.add_argument('--n-tasks',type=int,default=None);a=ap.parse_args()
 exact,te=run(a.scale,a.seed,None,a.n_tasks); online,to=run(a.scale,a.seed,.1,a.n_tasks)
 rows=[]
 for i,(x,y) in enumerate(zip(exact,online)):
  rows.append({'scale':a.scale,'seed':a.seed,'batch':i,'exact_objective':x.objective,'online_objective':y.objective,'realised_gap':(y.objective-x.objective)/max(abs(x.objective),1e-12),'certified_gap':y.certified_relative_gap,'exact_placement':';'.join(map(str,x.placement)),'online_placement':';'.join(map(str,y.placement)),'placement_hit':int(x.placement==y.placement),'exact_evals':x.certified_complete_evaluations,'online_evals':y.certified_complete_evaluations,'certificate_contains':int(y.certified_lower_bound<=x.objective+2e-6<=y.certified_upper_bound+2e-6)})
 p=Path(a.output);p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(p,index=False)
 print(json.dumps({'scale':a.scale,'seed':a.seed,'exact_runtime_s':te,'online_runtime_s':to,'max_realised_gap':max(r['realised_gap'] for r in rows),'max_certified_gap':max(r['certified_gap'] for r in rows),'placement_hits':sum(r['placement_hit'] for r in rows),'batches':len(rows),'certificates_valid':all(r['certificate_contains'] for r in rows)},indent=2))
if __name__=='__main__':main()

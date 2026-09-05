from __future__ import annotations
import itertools, sys, json
from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'generated_outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
from time import perf_counter
import numpy as np, pandas as pd
CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))
from harmonic_coop.final_policy import r6_certified_policy_kwargs
from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance, make_engine


def make_engine_tau(plant, kwargs, link_state, server_state, tau):
    merged=dict(kwargs)
    merged.update(r6_certified_policy_kwargs('harmonic', time_budget_s=None))
    merged['routing_window']=kwargs['routing_window']
    merged['precomputed_harmonic']=kwargs['precomputed_harmonic']
    merged['backlog_cost']=kwargs['backlog_cost']
    merged['certified_bound_safety']=float(tau)
    return make_engine(plant, merged, link_state, server_state, candidate_pool=None)

rows=[]
spec=AuditSpec()
for regime in REGIMES:
  for seed in [8111,8112]:
    plant,tasks,kwargs,link_state,server_state=build_instance(spec,seed,regime)
    tasks=tuple(sorted(tasks,key=lambda t:(t.arrival,t.task_id)))
    results={}
    for tau in [1e-9,1e-7,1e-6]:
      e=make_engine_tau(plant,kwargs,link_state,server_state,tau)
      t=perf_counter(); b=e.decide_batch(tasks); dt=perf_counter()-t
      results[tau]=b
      rows.append(dict(regime=regime,seed=seed,tau=tau,placement=';'.join(map(str,b.placement)),objective=b.objective,optimal=int(b.certified_optimal),gap=b.certified_relative_gap,evals=b.certified_complete_evaluations,expanded=b.certified_expanded_nodes,pruned_bound=b.certified_pruned_by_bound,pruned_queue=b.certified_pruned_by_queue,pruned_invariant=b.certified_pruned_by_invariant,runtime_s=dt))
    base=results[1e-9]
    print(regime,seed,'base',base.placement,base.objective,'1e-7',results[1e-7].placement,results[1e-7].objective,'1e-6',results[1e-6].placement,results[1e-6].objective)

df=pd.DataFrame(rows)
df.to_csv(str(OUTPUT_DIR / 'r7_tau_sensitivity.csv'),index=False)
print(df.to_string(index=False))

from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'generated_outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
import sys,time,types
from dataclasses import replace
import pandas as pd
CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))
from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance
from r6_m3_mechanism_campaign import batch_row, r6_engine

variants={
 'Full':{},
 'No assignment LP':{'certified_use_assignment_lp_bound':False},
 'No calendar bound':{'certified_use_calendar_bound':False},
 'No server-capacity LP':{'certified_use_queue_lp':False},
 'No bridge/invariant cert':{'certified_use_invariant_certificate':False},
 'No harmonic capacity LP':{'certified_use_capacity_lp':False},
 'Graph response bounds':{'certified_bound_model':'graph'},
 'Zero network-response bounds':{'certified_bound_model':'zero'},
 'No calendar landscape':{'certified_use_calendar_landscape':False},
 'No cuts':{},
}
rows=[]; spec=AuditSpec()
for regime in REGIMES:
  for seed in (940,941,942):
    plant,tasks,kwargs,ls,ss=build_instance(spec,seed,regime)
    for name,ov in variants.items():
      eng=r6_engine(plant,kwargs,ls,ss,overrides={**ov,'certified_bound_safety':1e-7})
      if name=='No cuts':
        orig=eng._build_certified_pair_cache
        def wrapped(self,tasks_,decision_time_,_orig=orig):
          c=_orig(tasks_,decision_time_)
          return replace(c,cut_sides=tuple(),cut_edges=tuple())
        eng._build_certified_pair_cache=types.MethodType(wrapped,eng)
      t0=time.perf_counter(); batch=eng.decide_batch(tasks); wall=time.perf_counter()-t0
      r=batch_row(batch,family='r7_mechanism_ablation',variant=name,regime=regime,seed=seed,K=spec.K,n_servers=spec.n_servers)
      r['wall_time_s']=wall; rows.append(r)
      print(regime,seed,name,r['complete_evaluations'],r['decision_time_s'],r['pruned_by_bound'],r['pruned_by_queue'],r['pruned_by_invariant'],r.get('pruned_by_capacity_lp',0),flush=True)
      pd.DataFrame(rows).to_csv(str(OUTPUT_DIR / 'r7_mechanism_ablation_rows.csv'),index=False)
df=pd.DataFrame(rows)
summary=df.groupby('variant',as_index=False).agg(
 n=('seed','size'),mean_evals=('complete_evaluations','mean'),median_evals=('complete_evaluations','median'),
 median_time_s=('decision_time_s','median'),mean_time_s=('decision_time_s','mean'),
 bound_prunes=('pruned_by_bound','sum'),server_prunes=('pruned_by_queue','sum'),bridge_prunes=('pruned_by_invariant','sum'),capacity_prunes=('pruned_by_capacity_lp','sum'),
 closed=('certified_optimal','sum'),max_gap=('certified_gap','max'))
full=float(summary.loc[summary.variant=='Full','mean_evals'].iloc[0])
summary['eval_increase_vs_full_pct']=100*(summary.mean_evals/full-1)
summary.sort_values('mean_evals').to_csv(str(OUTPUT_DIR / 'r7_mechanism_ablation_summary.csv'),index=False)
print('\nSUMMARY\n',summary.sort_values('mean_evals').to_string(index=False))

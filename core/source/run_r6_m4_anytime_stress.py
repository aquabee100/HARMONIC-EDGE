from pathlib import Path
import pandas as pd
from r5a1_screening_candidate_audit import AuditSpec, build_instance
from r6_m3_mechanism_campaign import r6_engine, build_queue_stress, build_bridge_stress, batch_row
out=Path('results/r6_m4_final');out.mkdir(parents=True,exist_ok=True)

p=out/'r6_m4_anytime_rows.csv'; rows=[] if not p.exists() else pd.read_csv(p).to_dict('records')
done={(int(r['seed']),float(r['refinement_budget_s'])) for r in rows}
for seed in (1230,1231,1232):
 spec=AuditSpec(K=4,n_servers=4)
 plant,tasks,kwargs,ls,ss=build_instance(spec,seed,'very_tight_loaded')
 exact=r6_engine(plant,kwargs,ls,ss).decide_batch(tasks)
 for budget in (0.02,0.05,0.10,0.15):
  if (seed,budget) in done: continue
  b=r6_engine(plant,kwargs,ls,ss,time_budget=budget).decide_batch(tasks)
  rows.append({'seed':seed,'refinement_budget_s':budget,'total_decision_time_s':b.decision_time_s,'objective':b.objective,'exact_objective':exact.objective,'realised_relative_gap':(b.objective-exact.objective)/max(abs(exact.objective),1e-12),'certified_relative_gap':b.certified_relative_gap,'lower_bound':b.certified_lower_bound,'upper_bound':b.certified_upper_bound,'certificate_contains_optimum':int(b.certified_lower_bound<=exact.objective+2e-6<=b.certified_upper_bound+2e-6),'complete_evaluations':b.certified_complete_evaluations,'expanded_nodes':b.certified_expanded_nodes,'timed_out':int(b.certified_timed_out)})
  pd.DataFrame(rows).to_csv(p,index=False)
  print('anytime',seed,budget,100*rows[-1]['realised_relative_gap'],100*rows[-1]['certified_relative_gap'],b.decision_time_s,flush=True)

p=out/'r6_m4_certificate_stress_rows.csv'; srows=[] if not p.exists() else pd.read_csv(p).to_dict('records')
done={(str(r['family']),int(r['seed']),str(r['variant'])) for r in srows}
for seed in (1030,1031,1032):
 plant,tasks,kwargs,ls,ss,spec=build_queue_stress(seed)
 for name,en in [('Queue LP on',True),('Queue LP off',False)]:
  key=('queue_stress',seed,name)
  if key in done: continue
  b=r6_engine(plant,kwargs,ls,ss,overrides={'certified_use_queue_lp':en}).decide_batch(tasks)
  srows.append(batch_row(b,family='queue_stress',variant=name,regime='queue_hall',seed=seed,K=spec.K,n_servers=spec.n_servers));pd.DataFrame(srows).to_csv(p,index=False)
  print('queue',seed,name,b.certified_pruned_by_queue,b.certified_complete_evaluations,flush=True)
 plant,tasks,kwargs,ls,ss,be=build_bridge_stress(seed)
 for name,en in [('Invariant certificate on',True),('Invariant certificate off',False)]:
  key=('invariant_stress',seed,name)
  if key in done: continue
  b=r6_engine(plant,kwargs,ls,ss,overrides={'certified_bound_model':'zero','certified_use_invariant_certificate':en,'certified_use_queue_lp':False,'certified_use_calendar_bound':False,'certified_branching_rule':'fixed','certified_use_greedy_warm_start':False,'certified_use_screen_warm_start':False}).decide_batch(tasks)
  rr=batch_row(b,family='invariant_stress',variant=name,regime='bridge_capacity',seed=seed,K=3,n_servers=4);rr['n_invariant_edges']=len(be);srows.append(rr);pd.DataFrame(srows).to_csv(p,index=False)
  print('inv',seed,name,b.certified_pruned_by_invariant,b.certified_complete_evaluations,flush=True)

from __future__ import annotations
from pathlib import Path
import argparse
import pandas as pd
from r5a1_screening_candidate_audit import AuditSpec,REGIMES,build_instance
from r6_m3_mechanism_campaign import exhaustive_oracle,r6_engine,r5_engine,batch_row,build_queue_stress,build_bridge_stress
from harmonic_coop.dynamic_offloading import InfeasibleBatchError
from harmonic_coop.registered_environment import require_registered_environment
require_registered_environment("run_r6_m4_freeze_incremental.py")

OUT=Path('results/r6_m4_freeze');OUT.mkdir(parents=True,exist_ok=True)
STD={
'HARMONIC-COOP':{},
'Graph-response landscape':{'certified_bound_model':'graph','certified_use_invariant_certificate':False},
'Separable harmonic bound':{'certified_use_calendar_bound':False,'certified_tangent_response_count':0},
'No capacity LP':{'certified_use_capacity_lp':False},
'No invariant certificate':{'certified_use_invariant_certificate':False},
'No queue LP':{'certified_use_queue_lp':False},
'Tree best-first search':{'certified_use_calendar_landscape':False},
}
SCALE={k:v for k,v in STD.items() if k in ['HARMONIC-COOP','Graph-response landscape','Separable harmonic bound','No capacity LP']}

def load(path):return [] if not path.exists() else pd.read_csv(path).to_dict('records')
def save(path,rows):pd.DataFrame(rows).to_csv(path,index=False)

def standard(seed,regime):
 path=OUT/'standard.csv';rows=load(path);done={(str(r['regime']),int(r['seed']),str(r['variant'])) for r in rows}
 spec=AuditSpec(); plant,tasks,kwargs,ls,ss=build_instance(spec,seed,regime);oracle=exhaustive_oracle(plant,tasks,kwargs,ls,ss)
 for name,over in STD.items():
  if (regime,seed,name) in done:continue
  print('standard',regime,seed,name,flush=True)
  b=r6_engine(plant,kwargs,ls,ss,overrides=over).decide_batch(tasks);rows.append(batch_row(b,family='standard',variant=name,regime=regime,seed=seed,oracle=oracle,K=3,n_servers=6));save(path,rows)
 if (regime,seed,'R5 top-three') not in done:
  b=r5_engine(plant,kwargs,ls,ss).decide_batch(tasks);r=batch_row(b,family='standard',variant='R5 top-three',regime=regime,seed=seed,oracle=oracle,K=3,n_servers=6);r['complete_evaluations']=int(b.screen_shortlist_size);r['evaluation_reduction_pct']=100*(1-b.screen_shortlist_size/oracle['total_placements']);rows.append(r);save(path,rows)
 if (regime,seed,'Particular-flow certified') not in done:
  try:
   b=r6_engine(plant,kwargs,ls,ss,solver_mode='particular').decide_batch(tasks);rows.append(batch_row(b,family='standard',variant='Particular-flow certified',regime=regime,seed=seed,oracle=oracle,K=3,n_servers=6))
  except InfeasibleBatchError: rows.append({'family':'standard','variant':'Particular-flow certified','regime':regime,'seed':seed,'K':3,'n_servers':6,'infeasible':1})
  save(path,rows)

def scaling(K,seed):
 path=OUT/'scaling.csv';rows=load(path);done={(int(r['K']),int(r['seed']),str(r['variant'])) for r in rows}
 spec=AuditSpec(K=K,n_servers=4);plant,tasks,kwargs,ls,ss=build_instance(spec,seed,'tight');oracle=exhaustive_oracle(plant,tasks,kwargs,ls,ss)
 for name,over in SCALE.items():
  if (K,seed,name) in done:continue
  print('scaling',K,seed,name,flush=True)
  b=r6_engine(plant,kwargs,ls,ss,overrides=over).decide_batch(tasks);rows.append(batch_row(b,family='scaling',variant=name,regime='tight',seed=seed,oracle=oracle,K=K,n_servers=4));save(path,rows)

def anytime(seed):
 path=OUT/'anytime.csv';rows=load(path);done={(int(r['seed']),float(r['refinement_budget_s'])) for r in rows}
 spec=AuditSpec(K=4,n_servers=4);p,t,k,ls,ss=build_instance(spec,seed,'very_tight_loaded');ex=r6_engine(p,k,ls,ss).decide_batch(t)
 for budget in (.02,.05,.1,.15):
  if (seed,budget) in done:continue
  b=r6_engine(p,k,ls,ss,time_budget=budget).decide_batch(t);rows.append({'seed':seed,'refinement_budget_s':budget,'total_decision_time_s':b.decision_time_s,'objective':b.objective,'exact_objective':ex.objective,'realised_relative_gap':(b.objective-ex.objective)/max(abs(ex.objective),1e-12),'certified_relative_gap':b.certified_relative_gap,'lower_bound':b.certified_lower_bound,'upper_bound':b.certified_upper_bound,'certificate_contains_optimum':int(b.certified_lower_bound<=ex.objective+2e-6<=b.certified_upper_bound+2e-6),'complete_evaluations':b.certified_complete_evaluations,'expanded_nodes':b.certified_expanded_nodes,'pruned_by_capacity_lp':b.certified_pruned_by_capacity_lp,'timed_out':int(b.certified_timed_out)});save(path,rows);print('anytime',seed,budget,100*b.certified_relative_gap,flush=True)

def stress(seed):
 path=OUT/'stress.csv';rows=load(path);done={(str(r['family']),int(r['seed']),str(r['variant'])) for r in rows}
 p,t,k,ls,ss,spec=build_queue_stress(seed)
 for name,en in [('Queue LP on',True),('Queue LP off',False)]:
  if ('queue',seed,name) in done:continue
  b=r6_engine(p,k,ls,ss,overrides={'certified_use_queue_lp':en}).decide_batch(t);r=batch_row(b,family='queue',variant=name,regime='queue_hall',seed=seed,K=4,n_servers=4);rows.append(r);save(path,rows)
 p,t,k,ls,ss,be=build_bridge_stress(seed)
 for name,en in [('Invariant certificate on',True),('Invariant certificate off',False)]:
  if ('invariant',seed,name) in done:continue
  b=r6_engine(p,k,ls,ss,overrides={'certified_bound_model':'zero','certified_use_invariant_certificate':en,'certified_use_queue_lp':False,'certified_use_calendar_bound':False,'certified_tangent_response_count':0,'certified_use_capacity_lp':False,'certified_branching_rule':'fixed','certified_use_greedy_warm_start':False,'certified_use_screen_warm_start':False}).decide_batch(t);r=batch_row(b,family='invariant',variant=name,regime='bridge',seed=seed,K=3,n_servers=4);rows.append(r);save(path,rows)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--seed',type=int,required=True);ap.add_argument('--regime');ap.add_argument('--K',type=int);a=ap.parse_args()
 {'standard':lambda:standard(a.seed,a.regime),'scaling':lambda:scaling(a.K,a.seed),'anytime':lambda:anytime(a.seed),'stress':lambda:stress(a.seed)}[a.mode]()

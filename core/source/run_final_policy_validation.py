from pathlib import Path
import pandas as pd
from r5a1_screening_candidate_audit import AuditSpec,build_instance
from r6_m3_mechanism_campaign import r6_engine
out=Path('results/r6_m4_freeze/final_policy.csv');rows=[] if not out.exists() else pd.read_csv(out).to_dict('records');done={(str(r['family']),int(r['K']),int(r['seed']),str(r['regime'])) for r in rows}
std=pd.read_csv('results/r6_m4_freeze/standard.csv');sc=pd.read_csv('results/r6_m4_freeze/scaling.csv')
for regime in ['nominal','tight','very_tight_loaded']:
 for seed in [940,941,942]:
  key=('standard',3,seed,regime)
  if key in done:continue
  spec=AuditSpec();p,t,k,ls,ss=build_instance(spec,seed,regime);b=r6_engine(p,k,ls,ss).decide_batch(t);ref=std[(std.variant=='HARMONIC-COOP')&(std.regime==regime)&(std.seed==seed)].iloc[0]
  rows.append({'family':'standard','K':3,'seed':seed,'regime':regime,'placement_hit':int(';'.join(map(str,b.placement))==ref.oracle_placement),'objective_gap':(b.objective-ref.oracle_objective)/abs(ref.oracle_objective),'evals':b.certified_complete_evaluations,'total':ref.total_placements,'decision_time_s':b.decision_time_s,'capacity_violation':b.capacity_violation,'equality_violation':b.equality_violation,'capacity_lp_pruned':b.certified_pruned_by_capacity_lp});pd.DataFrame(rows).to_csv(out,index=False);print(key,b.certified_complete_evaluations,flush=True)
for K in [3,4,5]:
 for seed in [1130,1131,1132]:
  key=('scaling',K,seed,'tight')
  if key in done:continue
  spec=AuditSpec(K=K,n_servers=4);p,t,k,ls,ss=build_instance(spec,seed,'tight');b=r6_engine(p,k,ls,ss).decide_batch(t);ref=sc[(sc.variant=='HARMONIC-COOP')&(sc.K==K)&(sc.seed==seed)].iloc[0]
  rows.append({'family':'scaling','K':K,'seed':seed,'regime':'tight','placement_hit':int(';'.join(map(str,b.placement))==ref.oracle_placement),'objective_gap':(b.objective-ref.oracle_objective)/abs(ref.oracle_objective),'evals':b.certified_complete_evaluations,'total':ref.total_placements,'decision_time_s':b.decision_time_s,'capacity_violation':b.capacity_violation,'equality_violation':b.equality_violation,'capacity_lp_pruned':b.certified_pruned_by_capacity_lp});pd.DataFrame(rows).to_csv(out,index=False);print(key,b.certified_complete_evaluations,flush=True)

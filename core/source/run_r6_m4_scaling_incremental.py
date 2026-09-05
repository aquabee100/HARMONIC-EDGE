from pathlib import Path
import pandas as pd
from r5a1_screening_candidate_audit import AuditSpec, build_instance
from r6_m3_mechanism_campaign import exhaustive_oracle, r6_engine, batch_row
from r6_m4_landscape_campaign import SCALING_VARIANTS

out=Path('results/r6_m4_final'); out.mkdir(parents=True,exist_ok=True)
path=out/'r6_m4_scaling_rows.csv'
rows=[]
if path.exists():
    rows=pd.read_csv(path).to_dict('records')
done={(int(r['K']),int(r['seed']),str(r['variant'])) for r in rows}
for K in (3,4,5):
  spec=AuditSpec(K=K,n_servers=4)
  for seed in (1130,1131,1132):
    missing=[v for v in SCALING_VARIANTS if (K,seed,v) not in done]
    if not missing: continue
    print(f'SCALING K={K} seed={seed} oracle',flush=True)
    plant,tasks,kwargs,ls,ss=build_instance(spec,seed,'tight')
    oracle=exhaustive_oracle(plant,tasks,kwargs,ls,ss)
    for variant in missing:
      print(f'  {variant}',flush=True)
      batch=r6_engine(plant,kwargs,ls,ss,overrides=SCALING_VARIANTS[variant]).decide_batch(tasks)
      rows.append(batch_row(batch,family='scaling',variant=variant,regime='tight',seed=seed,oracle=oracle,K=K,n_servers=spec.n_servers))
      pd.DataFrame(rows).to_csv(path,index=False)
print(pd.DataFrame(rows).groupby(['K','variant']).agg(hit=('placement_hit','mean'),evals=('complete_evaluations','mean'),red=('evaluation_reduction_pct','mean'),time=('decision_time_s','mean')))

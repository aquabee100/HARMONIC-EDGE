from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'generated_outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
import sys,time,pandas as pd
CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))
from r5a1_screening_candidate_audit import AuditSpec, build_instance
from r6_m3_mechanism_campaign import batch_row, r6_engine
rows=[]
for seed in (8111,8112):
 spec=AuditSpec(K=6,n_servers=4); plant,tasks,kwargs,ls,ss=build_instance(spec,seed,'tight')
 t0=time.perf_counter(); batch=r6_engine(plant,kwargs,ls,ss,overrides={},time_budget=30.0).decide_batch(tasks)
 r=batch_row(batch,family='r7_equal_budget',variant='harmonic_coop_30s',regime='tight',seed=seed,K=6,n_servers=4); r['wall_time_s']=time.perf_counter()-t0; rows.append(r)
 print(seed,r['certified_optimal'],r['certified_timed_out'],r['decision_time_s'],r['complete_evaluations'],flush=True)
pd.DataFrame(rows).to_csv(str(OUTPUT_DIR / 'r7_equal_budget_hc_k6_tail.csv'),index=False)

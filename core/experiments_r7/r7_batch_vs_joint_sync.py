from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'generated_outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
import sys,pandas as pd
from dataclasses import replace
CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / 'source'
sys.path.insert(0, str(SRC))
from r5a1_screening_candidate_audit import AuditSpec, build_instance
from r6_m3_mechanism_campaign import r6_engine
from r6_m2_certified_search_audit import exact_evaluate
rows=[]
for seed in (8110,8111,8112):
 spec=AuditSpec(K=6,n_servers=4); plant,tasks,kwargs,ls,ss=build_instance(spec,seed,'tight')
 tasks=tuple(sorted(tasks,key=lambda t:(t.arrival,t.task_id)))
 t0=max(float(t.arrival) for t in tasks)
 sync=tuple(replace(t,arrival=t0,deadline=t0+(float(t.deadline)-float(t.arrival))) for t in tasks)
 ej=r6_engine(plant,kwargs,ls,ss,overrides={'certified_bound_safety':1e-7},time_budget=30.0); bj=ej.decide_batch(sync)
 eb=r6_engine(plant,kwargs,ls,ss,overrides={'batch_size':3,'certified_bound_safety':1e-7},time_budget=30.0); bs=eb.run(sync); seq=tuple(int(s) for b in bs for s in b.placement)
 ee=r6_engine(plant,kwargs,ls,ss,overrides={'certified_bound_safety':1e-7},time_budget=30.0); ev=exact_evaluate(ee,sync,seq,t0)
 gap=float('inf') if not ev.feasible else 100*(ev.objective-bj.objective)/abs(bj.objective)
 rows.append({'seed':seed,'joint_placement':';'.join(map(str,bj.placement)),'batched_placement':';'.join(map(str,seq)),'same_placement':int(tuple(bj.placement)==seq),'joint_objective':bj.objective,'batched_placement_joint_score':ev.objective,'gap_pct':gap,'joint_eval_feasible':int(ev.feasible),'joint_time_s':bj.decision_time_s,'batch1_obj':bs[0].objective,'batch2_obj':bs[1].objective})
 pd.DataFrame(rows).to_csv(str(OUTPUT_DIR / 'r7_batch_vs_joint_sync_rows.csv'),index=False)
 print(seed,bj.placement,seq,bj.objective,ev.objective,gap,ev.feasible,flush=True)
df=pd.DataFrame(rows); finite=df[df.joint_eval_feasible==1]
s=pd.DataFrame([{'n':len(df),'feasible_joint_rescore':int(df.joint_eval_feasible.sum()),'same_placement_count':int(df.same_placement.sum()),'mean_gap_pct_finite':finite.gap_pct.mean() if len(finite) else float('nan'),'median_gap_pct_finite':finite.gap_pct.median() if len(finite) else float('nan'),'max_gap_pct_finite':finite.gap_pct.max() if len(finite) else float('nan')}]); s.to_csv(str(OUTPUT_DIR / 'r7_batch_vs_joint_sync_summary.csv'),index=False); print(s.to_string(index=False))

from __future__ import annotations
import itertools,csv
from pathlib import Path
import numpy as np
from harmonic_coop import DynamicHarmonicOffloadingEngine,harmonic_basis
from harmonic_coop.final_policy import r5_final_policy_kwargs
from stage3_configs import build_stage3_plant,generate_stage3_tasks,engine_kwargs

def run(seed):
 plant,hot=build_stage3_plant('N30',seed);tasks=generate_stage3_tasks(plant,hot,'N30',1.2,'high',seed);H=harmonic_basis(plant.cx)
 kw=dict(engine_kwargs());kw.update(r5_final_policy_kwargs('harmonic',timeline_mode='execution_only'))
 eng=DynamicHarmonicOffloadingEngine(plant,solver_mode='harmonic',rng_seed=seed,precomputed_harmonic=H,**kw)
 rows=[]
 for bi,start in enumerate(range(0,len(tasks),eng.batch_size)):
  chunk=tuple(sorted(tasks[start:start+eng.batch_size],key=lambda t:(t.arrival,t.task_id)));t=max(x.arrival for x in chunk)
  rec=[]
  for pl in itertools.product(plant.servers,repeat=len(chunk)):
   ev=eng._evaluate(chunk,tuple(map(int,pl)),t,solver_tol=1e-4)
   if ev.feasible:
    rec.append((float(ev.objective),float(np.max(ev.latency)),float(np.quantile(ev.latency,.95)),float(np.sum(ev.latency)),tuple(map(int,pl)),ev))
  rec.sort(key=lambda x:(x[0],x[4]));best=rec[0];min_tail=min(rec,key=lambda x:(x[1],x[0],x[4]))
  decision=eng.decide_batch(chunk);sel=next((x for x in rec if x[4]==tuple(decision.placement)),None)
  for gap in (0.0025,0.005,0.01,0.02,0.05):
   env=[x for x in rec if (x[0]-best[0])/max(abs(best[0]),1e-12)<=gap+1e-15]
   safe=min(env,key=lambda x:(x[1],x[0],x[4]))
   rows.append({'seed':seed,'batch':bi,'record_type':f'envelope_{gap}','selected':';'.join(map(str,safe[4])),'objective':safe[0],'max_latency':safe[1],'p95_latency':safe[2],'sum_latency':safe[3],'objective_gap_pct':100*(safe[0]-best[0])/max(abs(best[0]),1e-12),'tail_change_vs_best_pct':100*(safe[1]-best[1])/max(abs(best[1]),1e-12),'current_selected':';'.join(map(str,decision.placement))})
  for name,x in [('objective_best',best),('tail_best',min_tail),('current',sel)]:
   rows.append({'seed':seed,'batch':bi,'record_type':name,'selected':';'.join(map(str,x[4])),'objective':x[0],'max_latency':x[1],'p95_latency':x[2],'sum_latency':x[3],'objective_gap_pct':100*(x[0]-best[0])/max(abs(best[0]),1e-12),'tail_change_vs_best_pct':100*(x[1]-best[1])/max(abs(best[1]),1e-12),'current_selected':';'.join(map(str,decision.placement))})
 return rows

rows=[]
for seed in (1607,1610):rows+=run(seed)
p=Path(__file__).resolve().parent / 'results' / 'r5a7' / 'r5a8_tail_diagnosis.csv'
with p.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(p)

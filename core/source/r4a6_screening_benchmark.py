from __future__ import annotations
import csv
from pathlib import Path
from time import perf_counter
from harmonic_coop import DynamicHarmonicOffloadingEngine,harmonic_basis,summarise_dynamic_run
from stage3_configs import build_stage3_plant,generate_stage3_tasks,engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment

def one(scale,seed,screened):
    p,h=build_stage3_plant(scale,seed); tasks=generate_stage3_tasks(p,h,scale,1.2,'high',seed); H=harmonic_basis(p.cx); kw=dict(engine_kwargs())
    e=DynamicHarmonicOffloadingEngine(p,solver_mode='harmonic',precomputed_harmonic=H,rng_seed=seed,pairwise_refinement=True,max_pairwise_passes=2,particular_screened_placement=screened,search_solver_tol=1e-3,final_solver_tol=2e-5,**kw)
    t=perf_counter(); b=e.run(tasks); elapsed=perf_counter()-t; m=summarise_dynamic_run(b,p)
    return {'scale':scale,'seed':seed,'variant':'screened' if screened else 'direct','runtime_s':elapsed,'mean_decision_time_ms':m.mean_decision_time_ms,'deadline_miss_rate':m.deadline_miss_rate,'p95_latency':m.p95_latency,'mean_network_delay':m.mean_network_delay,'total_realised_objective':sum(x.realised_objective for x in b),'capacity_violations':m.capacity_violations,'workflow_violations':m.workflow_violations}

def main():
 require_registered_environment("r4a6_screening_benchmark.py")
 rows=[]
 for scale in ['N30','N60']:
  for seed in range(10):
   for screened in [False,True]:
    r=one(scale,seed,screened); rows.append(r); print(scale,seed,r['variant'],r['runtime_s'],flush=True)
 p=Path('results/r4a6/r4a6_screening_benchmark.csv')
 with p.open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()

from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from time import perf_counter
import numpy as np
from harmonic_coop import DynamicHarmonicOffloadingEngine,harmonic_basis,summarise_dynamic_run
from harmonic_coop.final_policy import r5_final_policy_kwargs
from stage3_configs import build_stage3_plant,generate_stage3_tasks,engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment

WEIGHTS=(0.0,0.25,0.5,0.75,1.0)
METHODS=('particular','harmonic')
SCALES=('N30','N60')

def run_one(scale,seed,method,weight):
    plant,hot=build_stage3_plant(scale,seed)
    tasks=generate_stage3_tasks(plant,hot,scale,1.2,'high',seed)
    H=harmonic_basis(plant.cx)
    kw=dict(engine_kwargs());kw.update(r5_final_policy_kwargs(method,timeline_mode='wall_clock'))
    kw['tail_latency_weight']=float(weight)
    eng=DynamicHarmonicOffloadingEngine(plant,solver_mode=method,rng_seed=seed,precomputed_harmonic=H,**kw)
    t0=perf_counter();batches=eng.run(tasks);runtime=perf_counter()-t0
    m=summarise_dynamic_run(batches,plant)
    tail_sum=float(sum(max((d.latency for d in b.decisions),default=0.0) for b in batches))
    total_tail_score=float(sum(b.realised_objective for b in batches))
    base_score=total_tail_score-float(weight)*tail_sum
    decisions=[d for b in batches for d in b.decisions]
    return {
      'campaign':'r5a8_tail_development','scale':scale,'seed':seed,'method':method,'tail_weight':weight,
      'n_tasks':m.n_tasks,'n_batches':m.n_batches,'deadline_miss_rate':m.deadline_miss_rate,
      'wall_deadline_miss_rate':m.wall_deadline_miss_rate,'wall_p95_latency':m.wall_p95_latency,'wall_mean_latency':m.wall_mean_latency,
      'execution_p95_latency':m.execution_p95_latency,'mean_network_delay':m.mean_network_delay,
      'base_complete_score':base_score,'tail_aware_score':total_tail_score,'batch_tail_sum':tail_sum,
      'mean_decision_time_ms':m.mean_decision_time_ms,'runtime_s':runtime,
      'capacity_violations':m.capacity_violations,'workflow_violations':m.workflow_violations,
      'max_capacity_violation':max((b.capacity_violation for b in batches),default=0.0),
      'max_equality_violation':max((b.equality_violation for b in batches),default=0.0),
      'max_workflow_violation':max((d.workflow_violation for d in decisions),default=0.0),
      'split_events':eng.split_event_count,'placement_signature':json.dumps([list(map(int,b.placement)) for b in batches],separators=(',',':')),
    }

def main():
    require_registered_environment("r5a8_tail_development.py")
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--seeds',nargs='+',type=int,default=list(range(2500,2530)));args=ap.parse_args()
    p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True);writer=None
    with p.open('w',newline='',encoding='utf-8') as f:
      for w in WEIGHTS:
       for scale in SCALES:
        for seed in args.seeds:
         for method in METHODS:
          r=run_one(scale,seed,method,w)
          if writer is None:writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
          writer.writerow(r);f.flush();print(w,scale,seed,method,f"p95={r['wall_p95_latency']:.4f}",f"base={r['base_complete_score']:.3f}",flush=True)
if __name__=='__main__':main()

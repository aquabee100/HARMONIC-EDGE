from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from time import perf_counter
import numpy as np
from harmonic_coop import DynamicHarmonicOffloadingEngine,harmonic_basis,summarise_dynamic_run
from harmonic_coop.final_policy import r5a8_final_policy_kwargs
from r5a10_metrics import base_realised_objective,total_tail_realised_objective
from stage3_configs import build_stage3_plant,generate_stage3_tasks,engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment

METHODS=('particular','harmonic')
SCALES=('N30','N60')

def run_one(scale:int|str,seed:int,method:str)->dict:
    plant,hot=build_stage3_plant(scale,seed)
    tasks=generate_stage3_tasks(plant,hot,scale,1.2,'high',seed)
    H=harmonic_basis(plant.cx)
    kw=dict(engine_kwargs()); kw.update(r5a8_final_policy_kwargs(method,timeline_mode='wall_clock'))
    eng=DynamicHarmonicOffloadingEngine(plant,solver_mode=method,rng_seed=seed,precomputed_harmonic=H,**kw)
    t0=perf_counter(); batches=eng.run(tasks); runtime=perf_counter()-t0
    m=summarise_dynamic_run(batches,plant); decisions=[d for b in batches for d in b.decisions]
    return {
      'campaign':'r5a10_primary','scale':scale,'seed':seed,'method':method,
      'n_tasks':m.n_tasks,'n_batches':m.n_batches,'n_nodes':plant.n_nodes,'n_edges':plant.cx.n_edges,'n_faces':plant.cx.n_faces,'beta_1':m.beta_1,
      'deadline_miss_rate':m.deadline_miss_rate,'p95_latency':m.p95_latency,'mean_latency':m.mean_latency,
      'execution_deadline_miss_rate':m.execution_deadline_miss_rate,'execution_p95_latency':m.execution_p95_latency,'execution_mean_latency':m.execution_mean_latency,
      'wall_deadline_miss_rate':m.wall_deadline_miss_rate,'wall_p95_latency':m.wall_p95_latency,'wall_mean_latency':m.wall_mean_latency,
      'mean_network_delay':m.mean_network_delay,'p95_network_delay':m.p95_network_delay,'mean_compute_wait':m.mean_compute_wait,
      'total_routing_objective':m.total_routing_objective,'total_realised_objective':total_tail_realised_objective(batches),'total_base_realised_objective':base_realised_objective(batches),
      'mean_decision_time_ms':m.mean_decision_time_ms,'mean_routing_solve_time_ms':m.mean_routing_solve_time_ms,
      'mean_nonrouting_decision_time_ms':m.mean_nonrouting_decision_time_ms,'runtime_s':runtime,
      'mean_routing_solves':float(np.mean([b.n_routing_solves for b in batches])) if batches else 0.0,
      'mean_shortlist_size':float(np.mean([b.screen_shortlist_size for b in batches])) if batches else 0.0,
      'fraction_shortlist3':float(np.mean([b.screen_shortlist_size==3 for b in batches])) if batches else 0.0,
      'capacity_violations':m.capacity_violations,'workflow_violations':m.workflow_violations,
      'max_capacity_violation':max((b.capacity_violation for b in batches),default=0.0),
      'max_equality_violation':max((b.equality_violation for b in batches),default=0.0),
      'max_workflow_violation':max((d.workflow_violation for d in decisions),default=0.0),
      'placement_signature':json.dumps([list(map(int,b.placement)) for b in batches],separators=(',',':')),
    }

def main():
    require_registered_environment("r5a10_primary.py")
    ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--seeds',nargs='+',type=int,default=list(range(3500,3530))); ap.add_argument('--scales',nargs='+',choices=SCALES,default=list(SCALES)); args=ap.parse_args()
    p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True);writer=None
    with p.open('w',newline='',encoding='utf-8') as f:
      for scale in args.scales:
       for seed in args.seeds:
        for method in METHODS:
         r=run_one(scale,seed,method)
         if writer is None: writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
         writer.writerow(r);f.flush();print(scale,seed,method,f"p95={r['wall_p95_latency']:.5f}",f"ms={r['mean_decision_time_ms']:.3f}",flush=True)
if __name__=='__main__':main()

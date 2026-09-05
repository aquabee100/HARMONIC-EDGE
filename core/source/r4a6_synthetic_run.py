from __future__ import annotations
import argparse, csv
from pathlib import Path
from time import perf_counter
import numpy as np
from harmonic_coop import DynamicHarmonicOffloadingEngine, harmonic_basis, summarise_dynamic_run
from harmonic_coop.final_policy import final_policy_kwargs
from stage3_configs import build_stage3_plant, generate_stage3_tasks, engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment

SCALES=("N30","N60"); METHODS=("particular","harmonic"); SEEDS=tuple(range(30))

def run_one(scale,seed,method,timeline="execution_only"):
    plant,hot=build_stage3_plant(scale,seed)
    tasks=generate_stage3_tasks(plant,hot,scale,1.2,"high",seed)
    t=perf_counter(); H=harmonic_basis(plant.cx); basis=perf_counter()-t
    kw=dict(engine_kwargs()); kw.update(final_policy_kwargs(method,timeline_mode=timeline))
    eng=DynamicHarmonicOffloadingEngine(plant,solver_mode=method,rng_seed=seed,precomputed_harmonic=H,**kw)
    t=perf_counter(); batches=eng.run(tasks); elapsed=perf_counter()-t
    m=summarise_dynamic_run(batches,plant); ds=[d for b in batches for d in b.decisions]
    return {
      "campaign":"wall_clock" if timeline=="wall_clock" else "synthetic",
      "scale":scale,"method":method,"seed":seed,"n_tasks":m.n_tasks,"n_batches":m.n_batches,
      "beta_1":m.beta_1,"deadline_miss_rate":m.deadline_miss_rate,"p95_latency":m.p95_latency,
      "mean_latency":m.mean_latency,"mean_network_delay":m.mean_network_delay,"p95_network_delay":m.p95_network_delay,
      "execution_deadline_miss_rate":m.execution_deadline_miss_rate,"execution_p95_latency":m.execution_p95_latency,
      "execution_mean_latency":m.execution_mean_latency,"wall_deadline_miss_rate":m.wall_deadline_miss_rate,
      "wall_p95_latency":m.wall_p95_latency,"wall_mean_latency":m.wall_mean_latency,
      "total_routing_objective":m.total_routing_objective,"total_realised_objective":sum(b.realised_objective for b in batches),
      "mean_decision_time_ms":m.mean_decision_time_ms,"mean_routing_solve_time_ms":m.mean_routing_solve_time_ms,
      "mean_nonrouting_decision_time_ms":m.mean_nonrouting_decision_time_ms,"basis_time_ms":1000*basis,
      "runtime_s":elapsed,"capacity_violations":m.capacity_violations,"workflow_violations":m.workflow_violations,
      "max_capacity_violation":max((b.capacity_violation for b in batches),default=0.0),
      "max_equality_violation":max((b.equality_violation for b in batches),default=0.0),
      "max_workflow_violation":max((d.workflow_violation for d in ds),default=0.0),
      "mean_pairwise_passes":float(np.mean([b.pairwise_iterations for b in batches])) if batches else 0.0,
      "mean_routing_solves":float(np.mean([b.n_routing_solves for b in batches])) if batches else 0.0,
    }

def main():
 require_registered_environment("r4a6_synthetic_run.py")
 ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--timeline',choices=['execution_only','wall_clock'],default='execution_only'); ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS)); args=ap.parse_args()
 rows=[]
 for scale in SCALES:
  for seed in args.seeds:
   for method in METHODS:
    r=run_one(scale,seed,method,args.timeline); rows.append(r); print(scale,seed,method,r['runtime_s'],flush=True)
 p=Path(args.output); p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
if __name__=='__main__': main()

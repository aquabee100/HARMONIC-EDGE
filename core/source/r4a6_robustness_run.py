from __future__ import annotations
import argparse,csv
from pathlib import Path
from time import perf_counter
from harmonic_coop import DynamicHarmonicOffloadingEngine,harmonic_basis,summarise_dynamic_run
from harmonic_coop.final_policy import final_policy_kwargs
from stage5b_configs import SCENARIOS,SEEDS_BY_SCALE,build_scenario_plant,generate_robust_tasks,engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment
METHODS=("particular","harmonic")

def run_one(scale,scenario,seed,method):
 plant,hot,meta=build_scenario_plant(scale,scenario,seed); tasks=generate_robust_tasks(plant,hot,scale,scenario,seed); H=harmonic_basis(plant.cx)
 kw=dict(engine_kwargs()); kw.update(final_policy_kwargs(method))
 eng=DynamicHarmonicOffloadingEngine(plant,solver_mode=method,rng_seed=seed,precomputed_harmonic=H,**kw)
 t=perf_counter(); batches=eng.run(tasks); elapsed=perf_counter()-t; m=summarise_dynamic_run(batches,plant); ds=[d for b in batches for d in b.decisions]
 return {"scale":scale,"scenario":scenario,"method":method,"seed":seed,"n_tasks":m.n_tasks,"n_batches":m.n_batches,"beta_1":m.beta_1,
 "deadline_miss_rate":m.deadline_miss_rate,"p95_latency":m.p95_latency,"mean_latency":m.mean_latency,"mean_network_delay":m.mean_network_delay,"p95_network_delay":m.p95_network_delay,
 "total_routing_objective":m.total_routing_objective,"total_realised_objective":sum(b.realised_objective for b in batches),"mean_decision_time_ms":m.mean_decision_time_ms,"runtime_s":elapsed,
 "capacity_violations":m.capacity_violations,"workflow_violations":m.workflow_violations,"max_capacity_violation":max((b.capacity_violation for b in batches),default=0.0),"max_equality_violation":max((b.equality_violation for b in batches),default=0.0),"max_workflow_violation":max((d.workflow_violation for d in ds),default=0.0),
 "failed_server":meta.failed_server,"degraded_edges":";".join(map(str,meta.degraded_edges)),"topology_family":meta.topology_family}

def main():
 require_registered_environment("r4a6_robustness_run.py")
 ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--scales',nargs='+',choices=list(SEEDS_BY_SCALE),default=list(SEEDS_BY_SCALE)); ap.add_argument('--scenarios',nargs='+',choices=list(SCENARIOS),default=list(SCENARIOS)); ap.add_argument('--seeds',nargs='+',type=int); ap.add_argument('--append',action='store_true'); args=ap.parse_args()
 p=Path(args.output); p.parent.mkdir(parents=True,exist_ok=True); write_header=not (args.append and p.exists())
 mode='a' if args.append else 'w'; f=p.open(mode,newline='',encoding='utf-8'); writer=None
 try:
  for scale in args.scales:
   seeds=args.seeds if args.seeds is not None else SEEDS_BY_SCALE[scale]
   for scenario in args.scenarios:
    for seed in seeds:
     for method in METHODS:
      r=run_one(scale,scenario,seed,method)
      if writer is None:
       writer=csv.DictWriter(f,fieldnames=list(r));
       if write_header: writer.writeheader()
      writer.writerow(r); f.flush(); print(scale,scenario,seed,method,r['runtime_s'],flush=True)
 finally: f.close()
if __name__=='__main__': main()

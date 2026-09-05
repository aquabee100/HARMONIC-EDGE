from __future__ import annotations
import argparse,csv
from pathlib import Path
from time import perf_counter
from harmonic_coop import PublishedBaselineEngineR4A8,harmonic_basis,summarise_dynamic_run
from stage3_configs import engine_kwargs
from stage5b_configs import SCENARIOS,SEEDS_BY_SCALE,build_scenario_plant,generate_robust_tasks
from harmonic_coop.registered_environment import require_registered_environment

METHODS=("data_msga_sahni2019","mhmt_pco_sahni2021","cec_zhang2022","spbp_zhao2025")

def run_one(scale,scenario,seed,method):
    plant,hot,meta=build_scenario_plant(scale,scenario,seed); tasks=generate_robust_tasks(plant,hot,scale,scenario,seed)
    H=harmonic_basis(plant.cx); kw=dict(engine_kwargs())
    eng=PublishedBaselineEngineR4A8(plant,published_mode=method,solver_mode="particular",rng_seed=seed,precomputed_harmonic=H,adaptation_coordinate_passes=0,**kw)
    t=perf_counter(); batches=eng.run(tasks); elapsed=perf_counter()-t; m=summarise_dynamic_run(batches,plant); ds=[d for b in batches for d in b.decisions]
    return {"campaign":"robustness_published_baselines","scale":scale,"scenario":scenario,"method":method,"seed":seed,
      "n_tasks":m.n_tasks,"n_batches":m.n_batches,"beta_1":m.beta_1,"deadline_miss_rate":m.deadline_miss_rate,
      "p95_latency":m.p95_latency,"mean_latency":m.mean_latency,"mean_network_delay":m.mean_network_delay,
      "p95_network_delay":m.p95_network_delay,"total_routing_objective":m.total_routing_objective,
      "total_realised_objective":float(sum(b.realised_objective for b in batches)),"mean_decision_time_ms":m.mean_decision_time_ms,"runtime_s":elapsed,
      "capacity_violations":m.capacity_violations,"workflow_violations":m.workflow_violations,
      "max_capacity_violation":max((b.capacity_violation for b in batches),default=0.0),"max_equality_violation":max((b.equality_violation for b in batches),default=0.0),
      "max_workflow_violation":max((d.workflow_violation for d in ds),default=0.0),"failed_server":meta.failed_server,
      "degraded_edges":";".join(map(str,meta.degraded_edges)),"topology_family":meta.topology_family}

def main():
    require_registered_environment("r4a8_robust_baselines.py")
    ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--scales',nargs='+',choices=list(SEEDS_BY_SCALE),default=list(SEEDS_BY_SCALE)); ap.add_argument('--scenarios',nargs='+',choices=list(SCENARIOS),default=list(SCENARIOS)); ap.add_argument('--seeds',nargs='+',type=int); args=ap.parse_args()
    p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True);writer=None
    with p.open('w',newline='',encoding='utf-8') as f:
      for scale in args.scales:
       seeds=args.seeds if args.seeds is not None else SEEDS_BY_SCALE[scale]
       for scenario in args.scenarios:
        for seed in seeds:
         for method in METHODS:
          r=run_one(scale,scenario,seed,method)
          if writer is None: writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
          writer.writerow(r);f.flush();print(scale,scenario,seed,method,flush=True)
if __name__=='__main__':main()

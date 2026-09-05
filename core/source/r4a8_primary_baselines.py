from __future__ import annotations
import argparse, csv
from pathlib import Path
from time import perf_counter
import numpy as np
from harmonic_coop import (
    DynamicHarmonicOffloadingEngine, PublishedBaselineEngineR4A8,
    PUBLISHED_METHODS_R4A8, harmonic_basis, summarise_dynamic_run,
)
from harmonic_coop.final_policy import final_policy_kwargs
from stage3_configs import build_stage3_plant, generate_stage3_tasks, engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment

SCALES=("N30","N60")
SEEDS=tuple(range(30))
METHODS=("harmonic_coop",)+PUBLISHED_METHODS_R4A8


def run_one(scale:str, seed:int, method:str)->dict:
    plant,hot=build_stage3_plant(scale,seed)
    tasks=generate_stage3_tasks(plant,hot,scale,1.2,"high",seed)
    H=harmonic_basis(plant.cx)
    kw=dict(engine_kwargs())
    if method=="harmonic_coop":
        kw.update(final_policy_kwargs("harmonic"))
        eng=DynamicHarmonicOffloadingEngine(plant,solver_mode="harmonic",rng_seed=seed,precomputed_harmonic=H,**kw)
    else:
        eng=PublishedBaselineEngineR4A8(plant,published_mode=method,solver_mode="particular",rng_seed=seed,precomputed_harmonic=H,adaptation_coordinate_passes=0,**kw)
    t=perf_counter(); batches=eng.run(tasks); elapsed=perf_counter()-t
    m=summarise_dynamic_run(batches,plant); ds=[d for b in batches for d in b.decisions]
    return {
        "campaign":"synthetic_published_baselines","scale":scale,"seed":seed,"method":method,
        "n_tasks":m.n_tasks,"n_batches":m.n_batches,"n_nodes":plant.n_nodes,"n_edges":plant.cx.n_edges,
        "n_faces":plant.cx.n_faces,"beta_1":m.beta_1,"deadline_miss_rate":m.deadline_miss_rate,
        "p95_latency":m.p95_latency,"mean_latency":m.mean_latency,"mean_network_delay":m.mean_network_delay,
        "p95_network_delay":m.p95_network_delay,"total_routing_objective":m.total_routing_objective,
        "total_realised_objective":float(sum(b.realised_objective for b in batches)),
        "mean_decision_time_ms":m.mean_decision_time_ms,"runtime_s":elapsed,
        "capacity_violations":m.capacity_violations,"workflow_violations":m.workflow_violations,
        "max_capacity_violation":max((b.capacity_violation for b in batches),default=0.0),
        "max_equality_violation":max((b.equality_violation for b in batches),default=0.0),
        "max_workflow_violation":max((d.workflow_violation for d in ds),default=0.0),
        "workflow_feasible":int(m.workflow_violations==0),
    }


def main():
    require_registered_environment("r4a8_primary_baselines.py")
    ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS)); ap.add_argument('--scales',nargs='+',choices=SCALES,default=list(SCALES)); args=ap.parse_args()
    p=Path(args.output); p.parent.mkdir(parents=True,exist_ok=True); writer=None
    with p.open('w',newline='',encoding='utf-8') as f:
        for scale in args.scales:
            for seed in args.seeds:
                for method in METHODS:
                    r=run_one(scale,seed,method)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(r)); writer.writeheader()
                    writer.writerow(r); f.flush()
                    print(scale,seed,method,f"miss={r['deadline_miss_rate']:.3f}",f"wf={r['workflow_violations']}",flush=True)
if __name__=='__main__': main()

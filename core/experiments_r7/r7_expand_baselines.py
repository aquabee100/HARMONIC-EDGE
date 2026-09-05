from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
import pandas as pd
import numpy as np

from harmonic_coop import harmonic_basis, summarise_dynamic_run
from harmonic_coop.published_baselines_r7 import (
    PublishedBaselineEngineR7, WorkflowConstrainedPublishedEngineR7,
    CLASSICAL_METHODS_R7,
)
from harmonic_coop.final_policy import FINAL_SOLVER_TOL, R5A8_TAIL_LATENCY_WEIGHT
from r5a11_metrics import base_realised_objective, total_tail_realised_objective
from stage3_configs import build_stage3_plant, generate_stage3_tasks, engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment

SCALES=("N30","N60")
METHODS=tuple(CLASSICAL_METHODS_R7)


def run_one(scale:str, seed:int, method:str, scope:str)->dict:
    plant,hot=build_stage3_plant(scale,seed)
    tasks=generate_stage3_tasks(plant,hot,scale,1.2,"high",seed)
    H=harmonic_basis(plant.cx)
    kw=dict(engine_kwargs())
    kw.update({
        "timeline_mode":"wall_clock",
        "split_infeasible_batches":True,
        "invariant_edge_tol":1e-10,
        "final_solver_tol":FINAL_SOLVER_TOL,
        "tail_latency_weight":R5A8_TAIL_LATENCY_WEIGHT,
    })
    cls=WorkflowConstrainedPublishedEngineR7 if scope=="registered" else PublishedBaselineEngineR7
    eng=cls(
        plant,published_mode=method,solver_mode="harmonic" if scope=="registered" else "particular",
        rng_seed=seed,precomputed_harmonic=H,adaptation_coordinate_passes=0,**kw
    )
    t0=perf_counter(); batches=eng.run(tasks); runtime=perf_counter()-t0
    m=summarise_dynamic_run(batches,plant); ds=[d for b in batches for d in b.decisions]
    return {
        "campaign":"r7_expanded_baselines",
        "scope":scope,"scale":scale,"seed":seed,"method":method,
        "n_tasks":m.n_tasks,"n_batches":m.n_batches,"beta_1":m.beta_1,
        "total_realised_objective":total_tail_realised_objective(batches),
        "total_base_realised_objective":base_realised_objective(batches),
        "execution_p95_latency":m.execution_p95_latency,
        "execution_mean_latency":m.execution_mean_latency,
        "mean_network_delay":m.mean_network_delay,
        "p95_network_delay":m.p95_network_delay,
        "mean_decision_time_ms":m.mean_decision_time_ms,
        "runtime_s":runtime,
        "capacity_violations":m.capacity_violations,
        "workflow_violations":m.workflow_violations,
        "max_capacity_violation":max((b.capacity_violation for b in batches),default=0.0),
        "max_equality_violation":max((b.equality_violation for b in batches),default=0.0),
        "max_workflow_violation":max((d.workflow_violation for d in ds),default=0.0),
        "placements":"|".join(",".join(map(str,b.placement)) for b in batches),
    }


def main():
    require_registered_environment("r7_expand_baselines.py")
    ap=argparse.ArgumentParser(); ap.add_argument("--output",required=True)
    ap.add_argument("--scope",choices=["registered","native"],required=True)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--seeds",nargs="+",type=int,default=list(range(5100,5130)))
    ap.add_argument("--scales",nargs="+",choices=SCALES,default=list(SCALES))
    ap.add_argument("--methods",nargs="+",default=list(METHODS))
    args=ap.parse_args()
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    old=pd.read_csv(out) if out.exists() else pd.DataFrame(); rows=old.to_dict("records") if not old.empty else []
    done=set()
    if not old.empty:
        done=set(zip(old.scope,old.scale,old.seed.astype(int),old.method))
    jobs=[(s,seed,m,args.scope) for s in args.scales for seed in args.seeds for m in args.methods if (args.scope,s,seed,m) not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs={ex.submit(run_one,*job):job for job in jobs}
        for i,fut in enumerate(as_completed(futs),1):
            r=fut.result(); rows.append(r)
            pd.DataFrame(rows).sort_values(["scope","scale","seed","method"]).to_csv(out,index=False)
            print(f"[{i}/{len(jobs)}] {r['scope']} {r['scale']} {r['seed']} {r['method']} J={r['total_realised_objective']:.3f} viol={r['workflow_violations']}",flush=True)

if __name__=="__main__": main()

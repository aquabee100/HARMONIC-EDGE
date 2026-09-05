from __future__ import annotations
import argparse
from pathlib import Path
from time import perf_counter
import pandas as pd
from harmonic_coop import (
    DynamicHarmonicOffloadingEngine, AlibabaTraceCatalog, TraceAwareDynamicEngine,
    harmonic_basis,
)
from harmonic_coop.final_policy import r5a8_final_policy_kwargs, r6_certified_policy_kwargs
from r6_m5_common import result_record
from stage3_configs import build_stage3_plant, engine_kwargs
from stage5c_configs import replay_config, MAX_BATCH_SPAN_S
from stage5d_swat_adapter import SWaTTraceCatalog, BoundedBatchDynamicEngine
from r5a7_external_adapter import ExternalWindowCatalog
from harmonic_coop.registered_environment import require_registered_environment

METHODS=("harmonic_coop","particular_control")


def build_dataset(dataset, plant, seed):
    if dataset in {"wadi","battledim","wustl"}:
        cat=ExternalWindowCatalog.load(Path('data')/dataset)
        tasks,meta=cat.make_tasks(plant,demand_scale=1.0)
        extra={"n_windows":len(cat.windows),"n_selected_tasks":len(tasks),"dataset_role":"chronological_covariates_only"}
        return tasks, BoundedBatchDynamicEngine, {"max_batch_span_s":1.0}, extra
    if dataset=="swat":
        cat=SWaTTraceCatalog.load(Path('data')/'swat')
        tasks,meta,face_counts=cat.make_tasks(plant,demand_scale=1.0,include_windows=None)
        extra={"n_windows":len(cat.catalog),"n_selected_tasks":len(tasks),"n_active_faces":len(face_counts),"dataset_role":"chronological_covariates_only"}
        return tasks, BoundedBatchDynamicEngine, {}, extra
    if dataset=="alibaba":
        cat=AlibabaTraceCatalog.load(Path('data')/'alibaba')
        cfg=replay_config(time_compression=21.0,max_workflows=333,selection_mode='contiguous',payload_multiplier=1.0)
        tasks=cat.make_tasks(plant,cfg); bg=cat.background_assignment(plant,seed)
        extra={"n_windows":333,"n_selected_tasks":len(tasks),"dataset_role":"trace_arrivals_payloads_and_background"}
        return tasks, TraceAwareDynamicEngine, {
            "trace_background":bg,"time_compression":cfg.time_compression,
            "min_headroom":cfg.min_headroom,"max_batch_span_s":MAX_BATCH_SPAN_S,
        }, extra
    raise ValueError(dataset)


def run_one(dataset,scale,seed,method,max_tasks=96):
    plant,_=build_stage3_plant(scale,seed)
    tasks,Engine,engine_extra,extra=build_dataset(dataset,plant,seed)
    tasks=tasks[:max_tasks]
    extra["external_task_cap"]=max_tasks
    extra["n_selected_tasks"]=len(tasks)
    H=harmonic_basis(plant.cx); kw=dict(engine_kwargs())
    if method=="harmonic_coop":
        kw.update(r6_certified_policy_kwargs("harmonic", timeline_mode="execution_only", time_budget_s=0.1)); solver="harmonic"
    else:
        kw.update(r5a8_final_policy_kwargs("particular", timeline_mode="execution_only")); solver="particular"
    eng=Engine(plant,solver_mode=solver,rng_seed=seed,precomputed_harmonic=H,**engine_extra,**kw)
    t0=perf_counter(); batches=eng.run(tasks); runtime=perf_counter()-t0
    extra.update({"dataset":dataset,"comparison_timeline":"execution_only_with_measured_decision_time"})
    return result_record(campaign="r6_m5b_external",scale=scale,seed=seed,method=method,plant=plant,batches=batches,runtime_s=runtime,extra=extra)


def main():
    require_registered_environment("r6_m5b_external.py")
    ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--dataset',required=True,choices=['alibaba','swat','wadi','battledim','wustl'])
    ap.add_argument('--scales',nargs='+',default=['N30','N60']); ap.add_argument('--max-tasks',type=int,default=96); ap.add_argument('--seeds',nargs='+',type=int,required=True); ap.add_argument('--methods',nargs='+',default=list(METHODS)); args=ap.parse_args()
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    old=pd.read_csv(out) if out.exists() else pd.DataFrame(); rows=old.to_dict('records') if not old.empty else []
    done=set(zip(old.dataset,old.scale,old.seed.astype(int),old.method)) if not old.empty else set()
    for scale in args.scales:
        for seed in args.seeds:
            for method in args.methods:
                if (args.dataset,scale,seed,method) in done: continue
                r=run_one(args.dataset,scale,seed,method,args.max_tasks);rows.append(r)
                pd.DataFrame(rows).sort_values(['dataset','scale','seed','method']).to_csv(out,index=False)
                print(args.dataset,scale,seed,method,r['n_tasks'],r['total_base_realised_objective'],r['runtime_s'],flush=True)
if __name__=='__main__':main()

from __future__ import annotations
import argparse
from pathlib import Path
from time import perf_counter
import pandas as pd
from harmonic_coop import DynamicHarmonicOffloadingEngine, harmonic_basis
from harmonic_coop.final_policy import r5a8_final_policy_kwargs, r6_certified_policy_kwargs
from r6_m5_common import result_record
from topology_controls import build_control_plant, generate_control_tasks, intended_workflow_residuals, engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment

METHODS=("harmonic_coop","particular_control")


def run_one(scale, beta, face_mode, seed, method):
    target_beta = None if face_mode == "no_faces" else int(beta)
    plant, intended_cx = build_control_plant(scale, seed, target_beta, face_mode)
    tasks = generate_control_tasks(plant, scale, seed)
    H=harmonic_basis(plant.cx); kw=dict(engine_kwargs())
    if method=="harmonic_coop":
        kw.update(r6_certified_policy_kwargs("harmonic", timeline_mode="execution_only", time_budget_s=0.1)); solver="harmonic"
    else:
        kw.update(r5a8_final_policy_kwargs("particular", timeline_mode="execution_only")); solver="particular"
    eng=DynamicHarmonicOffloadingEngine(plant,solver_mode=solver,rng_seed=seed,precomputed_harmonic=H,**kw)
    t0=perf_counter(); batches=eng.run(tasks); runtime=perf_counter()-t0
    decisions=[d for b in batches for d in b.decisions]
    intended=intended_workflow_residuals(decisions,tasks,intended_cx,engine_kwargs()["control_fraction"])
    return result_record(campaign="r6_m5b_topology",scale=scale,seed=seed,method=method,plant=plant,batches=batches,runtime_s=runtime,extra={
        "face_mode":face_mode,"target_beta_1":target_beta if target_beta is not None else -1,
        "intended_workflow_violations":int(sum(x>2e-6 for x in intended)),
        "max_intended_workflow_residual":max(intended,default=0.0),
    })


def main():
    require_registered_environment("r6_m5b_topology.py")
    ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--scale',required=True)
    ap.add_argument('--beta',type=int,default=5); ap.add_argument('--face-mode',choices=['operational','no_faces'],default='operational')
    ap.add_argument('--seeds',nargs='+',type=int,required=True); ap.add_argument('--methods',nargs='+',default=list(METHODS)); args=ap.parse_args()
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    old=pd.read_csv(out) if out.exists() else pd.DataFrame(); rows=old.to_dict('records') if not old.empty else []
    done=set(zip(old.scale,old.face_mode,old.target_beta_1.astype(int),old.seed.astype(int),old.method)) if not old.empty else set()
    tb=-1 if args.face_mode=='no_faces' else args.beta
    for seed in args.seeds:
        for method in args.methods:
            if (args.scale,args.face_mode,tb,seed,method) in done: continue
            r=run_one(args.scale,args.beta,args.face_mode,seed,method); rows.append(r)
            pd.DataFrame(rows).sort_values(['scale','face_mode','target_beta_1','seed','method']).to_csv(out,index=False)
            print(args.scale,args.face_mode,tb,seed,method,r['total_base_realised_objective'],flush=True)
if __name__=='__main__': main()

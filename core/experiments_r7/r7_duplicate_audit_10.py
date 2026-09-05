from __future__ import annotations
from pathlib import Path
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'generated_outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
from harmonic_coop import harmonic_basis
from harmonic_coop.published_baselines_r7 import WorkflowConstrainedPublishedEngineR7, DISTINCT_MAIN_METHODS_R7
from harmonic_coop.final_policy import FINAL_SOLVER_TOL,R5A8_TAIL_LATENCY_WEIGHT
from stage3_configs import build_stage3_plant,generate_stage3_tasks,engine_kwargs

ADJUST={'data_msga_sahni2019':2,'mhmt_pco_sahni2021':2}

def one(scale,seed,method):
    plant,hot=build_stage3_plant(scale,seed); tasks=generate_stage3_tasks(plant,hot,scale,1.2,'high',seed); H=harmonic_basis(plant.cx)
    kw=dict(engine_kwargs()); kw.update({'timeline_mode':'wall_clock','split_infeasible_batches':True,'invariant_edge_tol':1e-10,'final_solver_tol':FINAL_SOLVER_TOL,'tail_latency_weight':R5A8_TAIL_LATENCY_WEIGHT})
    eng=WorkflowConstrainedPublishedEngineR7(plant,published_mode=method,solver_mode='harmonic',rng_seed=seed,precomputed_harmonic=H,adaptation_coordinate_passes=ADJUST.get(method,0),**kw)
    b=eng.run(tasks)
    return {'scale':scale,'seed':seed,'method':method,'placements':[tuple(x.placement) for x in b]}

def main():
    jobs=[(s,seed,m) for s in ('N30','N60') for seed in range(5100,5110) for m in DISTINCT_MAIN_METHODS_R7]
    rows=[]
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs={ex.submit(one,*j):j for j in jobs}
        for i,f in enumerate(as_completed(futs),1):
            r=f.result(); rows.append(r); print(i,len(jobs),r['scale'],r['seed'],r['method'],flush=True)

    rr=[]
    for r in rows:
        for bi,p in enumerate(r['placements']): rr.append({'scale':r['scale'],'seed':r['seed'],'batch':bi,'method':r['method'],'placement':','.join(map(str,p))})
    pd.DataFrame(rr).sort_values(['scale','seed','batch','method']).to_csv(str(OUTPUT_DIR / 'r7_baseline_10_placement_audit.csv'),index=False)

if __name__=='__main__': main()

from __future__ import annotations
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from harmonic_coop import DynamicHarmonicOffloadingEngine, harmonic_basis, summarise_dynamic_run
from stage3_configs import build_stage3_plant, generate_stage3_tasks, engine_kwargs

SCALES=("N30","N60")
SEEDS=tuple(range(3))
METHODS=("particular","harmonic")

def kwargs(method):
    kw=dict(engine_kwargs())
    kw.update({
        "candidate_pool": None,
        "search_policy": "exhaustive_screen",
        "max_exhaustive_placements": 2000,
        "pairwise_refinement": False,
        "particular_screened_placement": method == "harmonic",
        "feasibility_corrected_screening": method == "harmonic",
        "harmonic_shortlist_size": 8 if method == "harmonic" else 1,
        "shortlist_solver_tol": 1e-4,
        "search_solver_tol": 1e-3,
        "final_solver_tol": 2e-5,
    })
    return kw

def run_one(scale,seed,method):
    plant,hot=build_stage3_plant(scale,seed)
    tasks=generate_stage3_tasks(plant,hot,scale,1.2,"high",seed)
    H=harmonic_basis(plant.cx)
    eng=DynamicHarmonicOffloadingEngine(plant,solver_mode=method,rng_seed=seed,precomputed_harmonic=H,**kwargs(method))
    t=perf_counter(); batches=eng.run(tasks); runtime=perf_counter()-t
    m=summarise_dynamic_run(batches,plant)
    return {
        "scale":scale,"seed":seed,"method":method,
        "miss":m.deadline_miss_rate,"p95":m.p95_latency,"mean":m.mean_latency,
        "net":m.mean_network_delay,"score":sum(b.realised_objective for b in batches),
        "decision_ms":m.mean_decision_time_ms,"runtime_s":runtime,
        "routing_solves":float(np.mean([b.n_routing_solves for b in batches])),
        "capacity_violations":m.capacity_violations,"workflow_violations":m.workflow_violations,
    }

rows=[]
for scale in SCALES:
    for seed in SEEDS:
        for method in METHODS:
            r=run_one(scale,seed,method); rows.append(r); print(r,flush=True)
p=Path("results/r5a1/r5a1_synthetic_pilot.csv"); p.parent.mkdir(parents=True,exist_ok=True)
with p.open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

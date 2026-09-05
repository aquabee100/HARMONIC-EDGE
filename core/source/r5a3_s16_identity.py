from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance, make_engine


def engine(plant, kwargs, link_state, server_state, accelerated):
    e = make_engine(plant, kwargs, link_state, server_state, candidate_pool=None)
    e.particular_screened_placement = True
    e.feasibility_corrected_screening = True
    e.search_policy = "exhaustive_screen"
    e.max_exhaustive_placements = 5000
    e.harmonic_shortlist_size = 2
    e.shortlist_solver_tol = 1e-7
    e.accelerated_exhaustive_screen = accelerated
    return e


def flows(batch):
    return np.vstack([d.commodity_flow for d in batch.decisions])


rows=[]
for regime in REGIMES:
    for seed in range(980,990):
        plant,tasks,kwargs,ls,ss=build_instance(AuditSpec(),seed,regime)
        legacy=engine(plant,kwargs,ls,ss,False).decide_batch(tasks)
        fast=engine(plant,kwargs,ls,ss,True).decide_batch(tasks)
        rows.append({
            "regime":regime,"seed":seed,
            "placement_identity":int(legacy.placement==fast.placement),
            "objective_gap":abs(legacy.objective-fast.objective),
            "flow_gap":float(np.max(np.abs(flows(legacy)-flows(fast)))),
            "legacy_ms":1000*legacy.decision_time_s,
            "fast_ms":1000*fast.decision_time_s,
            "legacy_solves":legacy.n_routing_solves,
            "fast_solves":fast.n_routing_solves,
            "capacity_violation":fast.capacity_violation,
            "equality_violation":fast.equality_violation,
        })
        print(regime,seed,rows[-1],flush=True)
out=Path("results/r5a3/r5a3_s16_identity.csv")
with out.open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

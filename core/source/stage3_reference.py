"""Small matched numerical-reference checks kept separate from deployable runs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter

from harmonic_coop import (
    DynamicHarmonicOffloadingEngine,
    compare_reduced_to_reference,
    particular_flows,
    solve_multicommodity_full_reference,
    solve_multicommodity_harmonic,
)
from stage3_configs import build_stage3_plant, engine_kwargs, generate_stage3_tasks, config_hash, release_hash
from harmonic_coop.registered_environment import require_registered_environment


def main() -> None:
    require_registered_environment("stage3_reference.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="stage3_results")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "stage3_reference_N30.csv"
    fields = [
        "scale", "load", "overlap", "seed", "beta_1", "n_edges", "n_commodities",
        "reduced_time_s", "reference_time_s", "relative_objective_gap", "flow_l2_gap",
        "reduced_capacity_violation", "reference_capacity_violation",
        "reduced_equality_violation", "reference_equality_violation",
        "both_success", "config_hash", "release_hash",
    ]
    rows = []
    for load in (1.0, 1.2):
        for overlap in ("medium", "high"):
            for seed in args.seeds:
                plant, hot = build_stage3_plant("N30", seed)
                tasks = generate_stage3_tasks(plant, hot, "N30", load, overlap, seed)[:2]
                eng = DynamicHarmonicOffloadingEngine(plant, solver_mode="harmonic", **engine_kwargs())
                decision_time = max(t.arrival for t in tasks)
                placement = eng._initial_placement(tasks, decision_time)
                commodities = eng._commodities(tasks, placement)
                cost = eng._routing_cost(decision_time, tasks, placement)
                cap = eng._batch_capacity()
                Xp = particular_flows(plant.cx, commodities)
                t0 = perf_counter(); red = solve_multicommodity_harmonic(plant.cx, commodities, cost, cap, harmonic=eng._harmonic, X_p=Xp); tr = perf_counter()-t0
                t0 = perf_counter(); reference = solve_multicommodity_full_reference(plant.cx, commodities, cost, cap, X0=Xp); tref = perf_counter()-t0
                cmp = compare_reduced_to_reference(red, reference)
                rows.append({
                    "scale": "N30", "load": load, "overlap": overlap, "seed": seed,
                    "beta_1": red.beta_1, "n_edges": red.n_edges, "n_commodities": red.n_commodities,
                    "reduced_time_s": tr, "reference_time_s": to, **cmp,
                    "config_hash": config_hash(), "release_hash": release_hash(),
                })
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(path)

if __name__ == "__main__":
    main()

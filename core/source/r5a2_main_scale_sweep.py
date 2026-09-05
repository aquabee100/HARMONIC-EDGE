from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from harmonic_coop import DynamicHarmonicOffloadingEngine, harmonic_basis, summarise_dynamic_run
from stage3_configs import build_stage3_plant, generate_stage3_tasks, engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment


def policy_kwargs(method: str, shortlist: int, timeline_mode: str) -> dict:
    kw = dict(engine_kwargs())
    kw.update({
        "candidate_pool": None,
        "search_policy": "exhaustive_screen",
        "max_exhaustive_placements": 2000,
        "pairwise_refinement": False,
        "particular_screened_placement": method == "harmonic",
        "feasibility_corrected_screening": method == "harmonic",
        "harmonic_shortlist_size": int(shortlist) if method == "harmonic" else 1,
        "shortlist_solver_tol": 1e-4,
        "search_solver_tol": 1e-3,
        "final_solver_tol": 2e-5,
        "timeline_mode": timeline_mode,
    })
    return kw


def run_one(scale: str, seed: int, method: str, shortlist: int, timeline_mode: str) -> dict:
    plant, hot = build_stage3_plant(scale, seed)
    tasks = generate_stage3_tasks(plant, hot, scale, 1.2, "high", seed)
    H = harmonic_basis(plant.cx)
    eng = DynamicHarmonicOffloadingEngine(
        plant, solver_mode=method, rng_seed=seed, precomputed_harmonic=H,
        **policy_kwargs(method, shortlist, timeline_mode),
    )
    t0 = perf_counter()
    batches = eng.run(tasks)
    runtime = perf_counter() - t0
    m = summarise_dynamic_run(batches, plant)
    selected_miss = m.wall_deadline_miss_rate if timeline_mode == "wall_clock" else m.execution_deadline_miss_rate
    selected_p95 = m.wall_p95_latency if timeline_mode == "wall_clock" else m.execution_p95_latency
    selected_mean = m.wall_mean_latency if timeline_mode == "wall_clock" else m.execution_mean_latency
    return {
        "scale": scale,
        "seed": seed,
        "method": method,
        "shortlist_size": int(shortlist) if method == "harmonic" else 0,
        "timeline_mode": timeline_mode,
        "miss": selected_miss,
        "p95": selected_p95,
        "mean": selected_mean,
        "network_delay": m.mean_network_delay,
        "realised_score": float(sum(b.realised_objective for b in batches)),
        "decision_ms": m.mean_decision_time_ms,
        "routing_solve_ms": m.mean_routing_solve_time_ms,
        "nonrouting_decision_ms": m.mean_nonrouting_decision_time_ms,
        "runtime_s": runtime,
        "mean_routing_solves": float(np.mean([b.n_routing_solves for b in batches])),
        "capacity_violations": m.capacity_violations,
        "workflow_violations": m.workflow_violations,
    }


def main() -> None:
    require_registered_environment("r5a2_main_scale_sweep.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--scale", choices=("N30", "N60"), required=True)
    ap.add_argument("--seed-start", type=int, default=700)
    ap.add_argument("--n-seeds", type=int, default=30)
    ap.add_argument("--shortlists", default="1,2,4,8,16")
    ap.add_argument("--timeline-mode", choices=("execution_only", "wall_clock"), default="execution_only")
    ap.add_argument("--include-particular", action="store_true")
    ap.add_argument("--particular-only", action="store_true")
    args = ap.parse_args()
    shortlists = tuple(sorted({int(x) for x in args.shortlists.split(",") if x.strip()}))

    rows: list[dict] = []
    for seed in range(args.seed_start, args.seed_start + args.n_seeds):
        configs = []
        if args.particular_only:
            configs = [("particular", 0)]
        else:
            if args.include_particular:
                configs.append(("particular", 0))
            configs.extend(("harmonic", L) for L in shortlists)
        for method, L in configs:
            row = run_one(args.scale, seed, method, L, args.timeline_mode)
            rows.append(row)
            print(row, flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()

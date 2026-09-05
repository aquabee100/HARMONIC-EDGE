from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from harmonic_coop import (
    DynamicHarmonicOffloadingEngine,
    harmonic_basis,
    summarise_dynamic_run,
)
from stage3_configs import build_stage3_plant, generate_stage3_tasks, engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment


def policy_kwargs(method: str, timeline_mode: str, accelerated: bool) -> dict:
    kw = dict(engine_kwargs())
    kw.update({
        "candidate_pool": None,
        "search_policy": "exhaustive_screen",
        "max_exhaustive_placements": 2000,
        "pairwise_refinement": False,
        "particular_screened_placement": method == "harmonic",
        "feasibility_corrected_screening": method == "harmonic",
        "harmonic_shortlist_size": 2 if method == "harmonic" else 1,
        "shortlist_solver_tol": 1e-4,
        "search_solver_tol": 1e-3,
        "final_solver_tol": 2e-5,
        "timeline_mode": timeline_mode,
        "accelerated_exhaustive_screen": accelerated,
    })
    return kw


def run_one(scale: str, seed: int, method: str, timeline_mode: str, accelerated: bool):
    plant, hot = build_stage3_plant(scale, seed)
    tasks = generate_stage3_tasks(plant, hot, scale, 1.2, "high", seed)
    eng = DynamicHarmonicOffloadingEngine(
        plant,
        solver_mode=method,
        rng_seed=seed,
        precomputed_harmonic=harmonic_basis(plant.cx),
        **policy_kwargs(method, timeline_mode, accelerated),
    )
    t0 = perf_counter()
    batches = eng.run(tasks)
    runtime = perf_counter() - t0
    metrics = summarise_dynamic_run(batches, plant)
    return batches, metrics, runtime


def flow_matrix(batch):
    return np.vstack([d.commodity_flow for d in batch.decisions])


def main() -> None:
    require_registered_environment("r5a3_acceleration_audit.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="results/r5a3")
    ap.add_argument("--seed-start", type=int, default=700)
    ap.add_argument("--n-seeds", type=int, default=30)
    ap.add_argument("--scales", default="N30,N60")
    ap.add_argument("--methods", default="particular,harmonic")
    ap.add_argument("--skip-identity", action="store_true")
    ap.add_argument("--skip-wall", action="store_true")
    args = ap.parse_args()
    scales = tuple(s.strip() for s in args.scales.split(",") if s.strip())
    methods = tuple(s.strip() for s in args.methods.split(",") if s.strip())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    identity_rows: list[dict] = []
    if not args.skip_identity:
        for scale in scales:
            for method in methods:
                for seed in range(args.seed_start, args.seed_start + args.n_seeds):
                    order = (False, True) if seed % 2 == 0 else (True, False)
                    runs = {}
                    for accelerated in order:
                        runs[accelerated] = run_one(
                            scale, seed, method, "execution_only", accelerated
                        )
                    legacy_b, legacy_m, legacy_runtime = runs[False]
                    fast_b, fast_m, fast_runtime = runs[True]
                    if len(legacy_b) != len(fast_b):
                        raise AssertionError("batch count changed")
                    placement_identity = all(
                        a.placement == b.placement for a, b in zip(legacy_b, fast_b)
                    )
                    max_obj_gap = max(
                        abs(a.objective - b.objective)
                        for a, b in zip(legacy_b, fast_b)
                    )
                    max_flow_gap = max(
                        float(np.max(np.abs(flow_matrix(a) - flow_matrix(b))))
                        for a, b in zip(legacy_b, fast_b)
                    )
                    row = {
                        "scale": scale,
                        "method": method,
                        "seed": seed,
                        "n_batches": len(legacy_b),
                        "placement_identity": int(placement_identity),
                        "max_objective_gap": max_obj_gap,
                        "max_flow_gap": max_flow_gap,
                        "legacy_decision_ms": legacy_m.mean_decision_time_ms,
                        "fast_decision_ms": fast_m.mean_decision_time_ms,
                        "decision_speedup": legacy_m.mean_decision_time_ms
                        / max(fast_m.mean_decision_time_ms, 1e-12),
                        "legacy_nonrouting_ms": legacy_m.mean_nonrouting_decision_time_ms,
                        "fast_nonrouting_ms": fast_m.mean_nonrouting_decision_time_ms,
                        "legacy_routing_ms": legacy_m.mean_routing_solve_time_ms,
                        "fast_routing_ms": fast_m.mean_routing_solve_time_ms,
                        "legacy_mean_solves": float(np.mean([b.n_routing_solves for b in legacy_b])),
                        "fast_mean_solves": float(np.mean([b.n_routing_solves for b in fast_b])),
                        "legacy_runtime_s": legacy_runtime,
                        "fast_runtime_s": fast_runtime,
                        "legacy_score": float(sum(b.realised_objective for b in legacy_b)),
                        "fast_score": float(sum(b.realised_objective for b in fast_b)),
                        "legacy_capacity_violations": legacy_m.capacity_violations,
                        "fast_capacity_violations": fast_m.capacity_violations,
                        "legacy_workflow_violations": legacy_m.workflow_violations,
                        "fast_workflow_violations": fast_m.workflow_violations,
                    }
                    identity_rows.append(row)
                    print(f"IDENTITY {scale} {method} {seed} same={placement_identity} speedup={row['decision_speedup']:.2f}x", flush=True)
        with (out / "r5a3_identity_timing.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(identity_rows[0]))
            w.writeheader(); w.writerows(identity_rows)

    wall_rows: list[dict] = []
    if not args.skip_wall:
        for scale in scales:
            for seed in range(args.seed_start, args.seed_start + args.n_seeds):
                for method in methods:
                    batches, m, runtime = run_one(
                        scale, seed, method, "wall_clock", True
                    )
                    row = {
                        "scale": scale,
                        "seed": seed,
                        "method": method,
                        "miss": m.wall_deadline_miss_rate,
                        "p95": m.wall_p95_latency,
                        "mean": m.wall_mean_latency,
                        "execution_miss": m.execution_deadline_miss_rate,
                        "execution_p95": m.execution_p95_latency,
                        "execution_mean": m.execution_mean_latency,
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
                    wall_rows.append(row)
                    print(f"WALL {scale} {method} {seed} ms={row['decision_ms']:.3f}", flush=True)
        with (out / "r5a3_wall_clock.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(wall_rows[0]))
            w.writeheader(); w.writerows(wall_rows)


if __name__ == "__main__":
    main()

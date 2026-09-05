"""Certify the fast online R4-A1 route against a strict re-solve.

The online algorithm uses a 2e-5 final SLSQP tolerance after particular-flow
placement screening.  This certificate re-solves every committed placement at
1e-8 from the same pre-decision state and reports attained-objective and
feasibility differences.  It does not place the strict audit on the online
critical path.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from harmonic_coop import DynamicHarmonicOffloadingEngine, harmonic_basis
from stage3_configs import build_stage3_plant, engine_kwargs, generate_stage3_tasks
from harmonic_coop.registered_environment import require_registered_environment

SCALES = ("N30", "N60")
SEEDS = tuple(range(10))
LOAD = 1.2
OVERLAP = "high"
ONLINE_TOL = 2e-5
STRICT_TOL = 1e-8


def main() -> None:
    require_registered_environment("r4a1_online_solver_certificate.py")
    rows = []
    for scale in SCALES:
        for seed in SEEDS:
            plant, hotspots = build_stage3_plant(scale, seed)
            tasks = generate_stage3_tasks(plant, hotspots, scale, LOAD, OVERLAP, seed)
            H = harmonic_basis(plant.cx)
            kwargs = dict(engine_kwargs())
            online = DynamicHarmonicOffloadingEngine(
                plant,
                solver_mode="harmonic",
                precomputed_harmonic=H,
                timeline_mode="wall_clock",
                particular_screened_placement=True,
                search_solver_tol=1e-3,
                final_solver_tol=ONLINE_TOL,
                rng_seed=seed,
                **kwargs,
            )
            for batch_index in range(0, len(tasks), online.batch_size):
                batch_tasks = tasks[batch_index:batch_index + online.batch_size]
                pre_link = online._link_available.copy()
                pre_server = online._server_available.copy()
                batch = online.decide_batch(batch_tasks)

                strict = DynamicHarmonicOffloadingEngine(
                    plant,
                    solver_mode="harmonic",
                    precomputed_harmonic=H,
                    timeline_mode="execution_only",
                    particular_screened_placement=False,
                    search_solver_tol=1e-3,
                    final_solver_tol=STRICT_TOL,
                    rng_seed=seed,
                    **kwargs,
                )
                strict._link_available[:] = pre_link
                strict._server_available[:] = pre_server
                decision_start = max(t.arrival for t in batch_tasks)
                online_X = np.vstack([d.commodity_flow for d in batch.decisions])
                strict_eval = strict._evaluate(
                    tuple(batch_tasks),
                    tuple(batch.placement),
                    float(decision_start),
                    warm_alpha=None,
                    solver_tol=STRICT_TOL,
                    mode_override="harmonic",
                )
                denom = max(abs(strict_eval.routing.objective), 1e-12)
                rows.append({
                    "scale": scale,
                    "seed": seed,
                    "batch": batch.batch_id,
                    "online_objective": batch.routing_objective,
                    "strict_objective": strict_eval.routing.objective,
                    "relative_objective_gap": abs(batch.routing_objective - strict_eval.routing.objective) / denom,
                    "flow_l2_gap": float(np.linalg.norm(online_X - strict_eval.routing.X)),
                    "online_capacity_violation": batch.capacity_violation,
                    "strict_capacity_violation": strict_eval.routing.capacity_violation,
                    "online_equality_violation": batch.equality_violation,
                    "strict_equality_violation": strict_eval.routing.equality_violation,
                    "strict_success": bool(strict_eval.feasible),
                })

    summary = {
        "online_tolerance": ONLINE_TOL,
        "strict_tolerance": STRICT_TOL,
        "n_pairs": len(rows),
        "max_relative_objective_gap": max(r["relative_objective_gap"] for r in rows),
        "mean_relative_objective_gap": float(np.mean([r["relative_objective_gap"] for r in rows])),
        "p95_relative_objective_gap": float(np.percentile([r["relative_objective_gap"] for r in rows], 95)),
        "max_flow_l2_gap": max(r["flow_l2_gap"] for r in rows),
        "max_online_capacity_violation": max(r["online_capacity_violation"] for r in rows),
        "max_strict_capacity_violation": max(r["strict_capacity_violation"] for r in rows),
        "max_online_equality_violation": max(r["online_equality_violation"] for r in rows),
        "max_strict_equality_violation": max(r["strict_equality_violation"] for r in rows),
        "all_strict_success": all(r["strict_success"] for r in rows),
    }
    summary["gate_pass"] = bool(
        summary["all_strict_success"]
        and summary["max_relative_objective_gap"] <= 1e-3
        and summary["max_online_capacity_violation"] <= 2e-6
        and summary["max_online_equality_violation"] <= 2e-7
    )
    out = {"summary": summary, "pairs": rows}
    path = Path("results/r4a1_online_solver_certificate.json")
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

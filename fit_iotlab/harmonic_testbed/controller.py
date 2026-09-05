from __future__ import annotations

from pathlib import Path
import json
import pandas as pd


def run_certified_controller(
    plant,
    tasks,
    *,
    r7_root: str | Path,
    batch_size: int = 3,
    refinement_budget_s: float | None = None,
    timeline_mode: str = "execution_only",
    seed: int = 0,
):
    import sys
    src = Path(r7_root) / "source"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

    from harmonic_coop.dynamic_offloading import (
        DynamicHarmonicOffloadingEngine,
        summarise_dynamic_run,
    )
    from harmonic_coop.final_policy import r6_certified_policy_kwargs
    from harmonic_coop.hodge import harmonic_basis

    kw = r6_certified_policy_kwargs(
        "harmonic",
        timeline_mode=timeline_mode,
        time_budget_s=refinement_budget_s,
    )
    engine = DynamicHarmonicOffloadingEngine(
        plant=plant,
        solver_mode="harmonic",
        batch_size=int(batch_size),
        candidate_pool=None,
        rng_seed=int(seed),
        precomputed_harmonic=harmonic_basis(plant.cx),
        **{k: v for k, v in kw.items() if k != "candidate_pool"},
    )

    decisions = engine.run(tasks)
    metrics = summarise_dynamic_run(decisions, plant)

    batch_rows = []
    task_rows = []
    for b in decisions:
        batch_rows.append({
            "batch_id": b.batch_id,
            "task_ids": json.dumps(list(b.task_ids)),
            "placement": json.dumps(list(b.placement)),
            "objective": b.objective,
            "realised_objective": b.realised_objective,
            "decision_time_s": b.decision_time_s,
            "routing_solve_time_s": b.routing_solve_time_s,
            "n_routing_solves": b.n_routing_solves,
            "beta_1": b.beta_1,
            "certified_lower_bound": b.certified_lower_bound,
            "certified_upper_bound": b.certified_upper_bound,
            "certified_relative_gap": b.certified_relative_gap,
            "certified_optimal": b.certified_optimal,
            "certified_timed_out": b.certified_timed_out,
            "expanded_nodes": b.certified_expanded_nodes,
            "generated_nodes": b.certified_generated_nodes,
            "complete_evaluations": b.certified_complete_evaluations,
            "pruned_by_bound": b.certified_pruned_by_bound,
            "pruned_by_queue": b.certified_pruned_by_queue,
            "pruned_by_invariant": b.certified_pruned_by_invariant,
            "pruned_by_capacity_lp": b.certified_pruned_by_capacity_lp,
        })
        for d in b.decisions:
            task_rows.append({
                "batch_id": b.batch_id,
                "task_id": d.task_id,
                "workflow_id": d.workflow_id,
                "source": d.source,
                "server": d.server,
                "arrival_s": d.arrival,
                "deadline_s": d.deadline,
                "pred_network_delay_s": d.execution_network_delay or d.network_delay,
                "pred_compute_wait_s": d.compute_wait,
                "pred_completion_s": d.execution_completion or d.completion,
                "pred_latency_s": d.execution_latency or d.latency,
                "pred_met_deadline": bool(d.met_deadline_execution),
                "workflow_violation": d.workflow_violation,
            })

    return pd.DataFrame(batch_rows), pd.DataFrame(task_rows), metrics

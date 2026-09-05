from __future__ import annotations

import json
from time import perf_counter
from typing import Iterable

import numpy as np

from harmonic_coop import summarise_dynamic_run
from r5a10_metrics import base_realised_objective, total_tail_realised_objective


def certified_summary(batches) -> dict:
    if not batches:
        return {
            "mean_certified_gap": 0.0,
            "max_certified_gap": 0.0,
            "certified_optimal_fraction": 0.0,
            "certified_timeout_fraction": 0.0,
            "mean_complete_evaluations": 0.0,
            "mean_expanded_nodes": 0.0,
            "mean_pruned_by_bound": 0.0,
            "mean_pruned_by_invariant": 0.0,
            "mean_pruned_by_capacity_lp": 0.0,
        }
    return {
        "mean_certified_gap": float(np.mean([b.certified_relative_gap for b in batches])),
        "max_certified_gap": float(np.max([b.certified_relative_gap for b in batches])),
        "certified_optimal_fraction": float(np.mean([bool(b.certified_optimal) for b in batches])),
        "certified_timeout_fraction": float(np.mean([bool(b.certified_timed_out) for b in batches])),
        "mean_complete_evaluations": float(np.mean([b.certified_complete_evaluations for b in batches])),
        "mean_expanded_nodes": float(np.mean([b.certified_expanded_nodes for b in batches])),
        "mean_pruned_by_bound": float(np.mean([b.certified_pruned_by_bound for b in batches])),
        "mean_pruned_by_invariant": float(np.mean([b.certified_pruned_by_invariant for b in batches])),
        "mean_pruned_by_capacity_lp": float(np.mean([b.certified_pruned_by_capacity_lp for b in batches])),
    }


def result_record(*, campaign: str, scale: str, seed: int, method: str, plant, batches, runtime_s: float, extra: dict | None = None) -> dict:
    m = summarise_dynamic_run(batches, plant)
    decisions = [d for b in batches for d in b.decisions]
    out = {
        "campaign": campaign,
        "scale": scale,
        "seed": int(seed),
        "method": method,
        "n_tasks": m.n_tasks,
        "n_batches": m.n_batches,
        "n_nodes": plant.n_nodes,
        "n_edges": plant.cx.n_edges,
        "n_faces": plant.cx.n_faces,
        "n_servers": len(plant.servers),
        "beta_1": m.beta_1,
        "deadline_miss_rate": m.deadline_miss_rate,
        "p95_latency": m.p95_latency,
        "mean_latency": m.mean_latency,
        "execution_deadline_miss_rate": m.execution_deadline_miss_rate,
        "execution_p95_latency": m.execution_p95_latency,
        "execution_mean_latency": m.execution_mean_latency,
        "wall_deadline_miss_rate": m.wall_deadline_miss_rate,
        "wall_p95_latency": m.wall_p95_latency,
        "wall_mean_latency": m.wall_mean_latency,
        "mean_network_delay": m.mean_network_delay,
        "p95_network_delay": m.p95_network_delay,
        "mean_compute_wait": m.mean_compute_wait,
        "total_routing_objective": m.total_routing_objective,
        "total_realised_objective": total_tail_realised_objective(batches),
        "total_base_realised_objective": base_realised_objective(batches),
        "mean_decision_time_ms": m.mean_decision_time_ms,
        "mean_routing_solve_time_ms": m.mean_routing_solve_time_ms,
        "mean_nonrouting_decision_time_ms": m.mean_nonrouting_decision_time_ms,
        "runtime_s": float(runtime_s),
        "mean_routing_solves": float(np.mean([b.n_routing_solves for b in batches])) if batches else 0.0,
        "split_batches": int(sum(b.split_depth > 0 for b in batches)),
        "max_split_depth": max((b.split_depth for b in batches), default=0),
        "capacity_violations": m.capacity_violations,
        "workflow_violations": m.workflow_violations,
        "max_capacity_violation": max((b.capacity_violation for b in batches), default=0.0),
        "max_equality_violation": max((b.equality_violation for b in batches), default=0.0),
        "max_workflow_violation": max((d.workflow_violation for d in decisions), default=0.0),
        "placement_signature": json.dumps([list(map(int, b.placement)) for b in batches], separators=(",", ":")),
    }
    if method == "harmonic_coop":
        out.update(certified_summary(batches))
    else:
        out.update({
            "mean_certified_gap": np.nan,
            "max_certified_gap": np.nan,
            "certified_optimal_fraction": np.nan,
            "certified_timeout_fraction": np.nan,
            "mean_complete_evaluations": np.nan,
            "mean_expanded_nodes": np.nan,
            "mean_pruned_by_bound": np.nan,
            "mean_pruned_by_invariant": np.nan,
            "mean_pruned_by_capacity_lp": np.nan,
        })
    if extra:
        out.update(extra)
    return out

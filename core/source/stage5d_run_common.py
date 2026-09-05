"""Shared execution helpers for Stage 5D SWaT replay."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from harmonic_coop import harmonic_basis, summarise_dynamic_run
from harmonic_coop.final_policy import final_policy_kwargs
from stage3_configs import build_stage3_plant, engine_kwargs
from stage5d_configs import adapter_hash, core_hash
from stage5d_swat_adapter import BoundedBatchDynamicEngine, SWaTTraceCatalog


def _safe_percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, float), q)) if values else float("nan")


def run_one(
    catalog: SWaTTraceCatalog,
    scale: str,
    seed: int,
    method: str,
    demand_scale: float,
    config_hash: str,
    include_windows: list[str] | None = None,
):
    plant, _ = build_stage3_plant(scale, seed)
    tasks, metadata, face_counts = catalog.make_tasks(
        plant,
        demand_scale=demand_scale,
        include_windows=include_windows,
    )
    Hs = harmonic_basis(plant.cx)
    final_kw = final_policy_kwargs(method)
    engine = BoundedBatchDynamicEngine(
        plant,
        solver_mode=method,
        rng_seed=seed,
        precomputed_harmonic=Hs,
        **engine_kwargs(),
        **final_kw,
    )
    t0 = perf_counter()
    batches = engine.run(tasks)
    runtime = perf_counter() - t0
    metrics = summarise_dynamic_run(batches, plant)
    decisions = [d for b in batches for d in b.decisions]

    max_cap = max((b.capacity_violation for b in batches), default=0.0)
    max_eq = max((b.equality_violation for b in batches), default=0.0)
    max_wf = max((d.workflow_violation for d in decisions), default=0.0)
    task_by_id = {t.task_id: t for t in tasks}

    summary = {
        "scale": scale,
        "seed": int(seed),
        "method": method,
        "demand_scale": float(demand_scale),
        "n_nodes": plant.n_nodes,
        "n_edges": plant.cx.n_edges,
        "n_faces": plant.cx.n_faces,
        "beta_1": metrics.beta_1,
        "n_tasks": metrics.n_tasks,
        "n_batches": metrics.n_batches,
        "n_logical_workflows": len(catalog.catalog),
        "n_active_faces": len(face_counts),
        "coverage_floor_tasks": sum(int(m.coverage_floor) for m in metadata.values()),
        "face_collisions": max(len(catalog.catalog) - plant.cx.n_faces, 0),
        "deadline_miss_rate": metrics.deadline_miss_rate,
        "p95_latency": metrics.p95_latency,
        "mean_latency": metrics.mean_latency,
        "mean_network_delay": metrics.mean_network_delay,
        "p95_network_delay": metrics.p95_network_delay,
        "mean_compute_wait": metrics.mean_compute_wait,
        "total_routing_objective": metrics.total_routing_objective,
        "total_routing_gain": metrics.total_routing_gain,
        "mean_harmonic_opportunity": metrics.mean_harmonic_opportunity,
        "mean_decision_time_ms": metrics.mean_decision_time_ms,
        "runtime_s": runtime,
        "capacity_violations": metrics.capacity_violations,
        "workflow_violations": metrics.workflow_violations,
        "max_capacity_violation": max_cap,
        "max_equality_violation": max_eq,
        "max_workflow_violation": max_wf,
        "config_hash": config_hash,
        "core_hash": core_hash(),
        "adapter_hash": adapter_hash(),
    }

    grouped = defaultdict(list)
    for d in decisions:
        grouped[metadata[d.task_id].stratum].append(d)
    stratum_rows = []
    expected_strata = [
        "normal", "attack", "transition_or_recovery", "post_attack",
        "pre_start", "post_stop",
    ]
    for stratum in expected_strata:
        ds = grouped.get(stratum, [])
        lat = [float(d.latency) for d in ds]
        net = [float(d.network_delay) for d in ds]
        misses = sum(not d.met_deadline for d in ds)
        stratum_rows.append({
            "scale": scale,
            "seed": int(seed),
            "method": method,
            "demand_scale": float(demand_scale),
            "stratum": stratum,
            "n_tasks": len(ds),
            "deadline_miss_rate": misses / len(ds) if ds else float("nan"),
            "p95_latency": _safe_percentile(lat, 95),
            "mean_latency": float(np.mean(lat)) if lat else float("nan"),
            "mean_network_delay": float(np.mean(net)) if net else float("nan"),
            "p95_network_delay": _safe_percentile(net, 95),
            "config_hash": config_hash,
            "core_hash": summary["core_hash"],
            "adapter_hash": summary["adapter_hash"],
        })

    priority_groups = defaultdict(list)
    for d in decisions:
        priority_groups[metadata[d.task_id].priority].append(d)
    priority_rows = []
    for priority in ["SAFETY", "CRITICAL", "HIGH", "LOW"]:
        ds = priority_groups.get(priority, [])
        lat = [float(d.latency) for d in ds]
        net = [float(d.network_delay) for d in ds]
        misses = sum(not d.met_deadline for d in ds)
        priority_rows.append({
            "scale": scale,
            "seed": int(seed),
            "method": method,
            "demand_scale": float(demand_scale),
            "priority": priority,
            "n_tasks": len(ds),
            "deadline_miss_rate": misses / len(ds) if ds else float("nan"),
            "p95_latency": _safe_percentile(lat, 95),
            "mean_latency": float(np.mean(lat)) if lat else float("nan"),
            "mean_network_delay": float(np.mean(net)) if net else float("nan"),
            "config_hash": config_hash,
            "core_hash": summary["core_hash"],
            "adapter_hash": summary["adapter_hash"],
        })

    return summary, stratum_rows, priority_rows

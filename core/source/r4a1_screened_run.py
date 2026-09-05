"""R4-A1 screened-placement wall-clock campaign.

This targeted engineering campaign keeps the R3 task/topology generator and
mathematical algorithm fixed while evaluating a deployment timeline in which a
batch cannot start transmission until its placement/routing decision is ready.
The cell-complex basis is precomputed once per static topology and reported
separately from online decision time.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from harmonic_coop import DynamicHarmonicOffloadingEngine, harmonic_basis, summarise_dynamic_run
from stage3_configs import build_stage3_plant, engine_kwargs, generate_stage3_tasks
from harmonic_coop.registered_environment import require_registered_environment

SCALES = ("N30", "N60")
METHODS = ("particular", "harmonic")
SEEDS = tuple(range(30))
LOAD = 1.2
OVERLAP = "high"
SEARCH_TOL = 1e-3
FINAL_TOL = 2e-5


def _existing(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = {(r["scale"], r["method"], r["seed"]) for r in rows}
    if len(keys) != len(rows):
        raise RuntimeError(f"duplicate rows in {path}")
    return keys


def _row(scale: str, method: str, seed: int) -> dict:
    plant, hotspots = build_stage3_plant(scale, seed)
    tasks = generate_stage3_tasks(plant, hotspots, scale, LOAD, OVERLAP, seed)
    t_basis = perf_counter()
    H = harmonic_basis(plant.cx)
    basis_time_s = perf_counter() - t_basis

    kwargs = dict(engine_kwargs())
    engine = DynamicHarmonicOffloadingEngine(
        plant,
        solver_mode=method,
        precomputed_harmonic=H,
        timeline_mode="wall_clock",
        search_solver_tol=SEARCH_TOL,
        final_solver_tol=FINAL_TOL,
        rng_seed=seed,
        particular_screened_placement=(method == "harmonic"),
        **kwargs,
    )
    t0 = perf_counter()
    batches = engine.run(tasks)
    total_runtime_s = perf_counter() - t0
    metrics = summarise_dynamic_run(batches, plant)
    decision_ms = np.asarray([1000.0 * b.decision_time_s for b in batches], float)
    applied_ms = np.asarray([1000.0 * b.applied_decision_overhead_s for b in batches], float)
    return {
        "scale": scale,
        "method": method,
        "seed": seed,
        "n_nodes": plant.n_nodes,
        "n_edges": plant.cx.n_edges,
        "n_faces": plant.cx.n_faces,
        "beta_1": H.beta_1,
        "n_tasks": metrics.n_tasks,
        "n_batches": metrics.n_batches,
        "load": LOAD,
        "overlap": OVERLAP,
        "search_solver_tol": SEARCH_TOL,
        "final_solver_tol": FINAL_TOL,
        "basis_time_ms": 1000.0 * basis_time_s,
        "execution_deadline_miss_rate": metrics.execution_deadline_miss_rate,
        "execution_mean_latency": metrics.execution_mean_latency,
        "execution_p95_latency": metrics.execution_p95_latency,
        "wall_deadline_miss_rate": metrics.wall_deadline_miss_rate,
        "wall_mean_latency": metrics.wall_mean_latency,
        "wall_p95_latency": metrics.wall_p95_latency,
        "mean_decision_time_ms": metrics.mean_decision_time_ms,
        "p95_decision_time_ms": float(np.percentile(decision_ms, 95)),
        "max_decision_time_ms": float(np.max(decision_ms)),
        "mean_applied_overhead_ms": float(np.mean(applied_ms)),
        "mean_overhead_per_task_ms": metrics.mean_decision_overhead_per_task_ms,
        "mean_routing_solve_time_ms": metrics.mean_routing_solve_time_ms,
        "mean_nonrouting_decision_time_ms": metrics.mean_nonrouting_decision_time_ms,
        "total_runtime_s": total_runtime_s,
        "mean_reduced_dimension": metrics.mean_reduced_dimension,
        "mean_full_dimension": metrics.mean_full_dimension,
        "capacity_violations": metrics.capacity_violations,
        "workflow_violations": metrics.workflow_violations,
        "max_capacity_violation": max((b.capacity_violation for b in batches), default=0.0),
        "max_equality_violation": max((b.equality_violation for b in batches), default=0.0),
        "n_routing_solves": sum(b.n_routing_solves for b in batches),
        "status": "ok",
        "error": "",
    }


def main() -> None:
    require_registered_environment("r4a1_screened_run.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results/r4a1_screened_decision_overhead.csv")
    ap.add_argument("--scales", nargs="+", choices=SCALES, default=list(SCALES))
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--fail-fast", action="store_true")
    args = ap.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = _existing(out)
    fieldnames = None
    if out.exists():
        with out.open(newline="", encoding="utf-8") as f:
            fieldnames = next(csv.reader(f))
    for scale in args.scales:
        for seed in args.seeds:
            rows = []
            for method in args.methods:
                key = (scale, method, str(seed))
                if key in existing:
                    continue
                try:
                    row = _row(scale, method, seed)
                except Exception as exc:
                    if args.fail_fast:
                        raise
                    traceback.print_exc()
                    row = {"scale": scale, "method": method, "seed": seed,
                           "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                if fieldnames is None:
                    if row.get("status") != "ok":
                        raise RuntimeError("first row failed; schema unavailable")
                    fieldnames = list(row)
                for k in fieldnames:
                    row.setdefault(k, "")
                rows.append(row)
            if rows:
                with out.open("a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    if f.tell() == 0:
                        w.writeheader()
                    w.writerows(rows)
                print(f"{scale} seed={seed}: {sum(r['status']=='ok' for r in rows)}/{len(rows)} ok", flush=True)


if __name__ == "__main__":
    main()

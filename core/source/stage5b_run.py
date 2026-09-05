"""Run the pre-registered Stage-5B confirmatory robustness campaign."""
from __future__ import annotations

import argparse
import csv
import traceback
from pathlib import Path
from time import perf_counter

from harmonic_coop import DynamicHarmonicOffloadingEngine, summarise_dynamic_run
from stage5b_configs import (
    METHODS,
    SCENARIOS,
    SEEDS_BY_SCALE,
    algorithm_hash,
    build_scenario_plant,
    config_hash,
    engine_kwargs,
    generate_robust_tasks,
    release_hash,
)
from harmonic_coop.registered_environment import require_registered_environment

FIELDS = [
    "scale", "scenario", "method", "seed", "n_nodes", "n_edges", "n_faces", "beta_1",
    "failed_server", "degraded_edges", "topology_family", "n_tasks", "n_batches",
    "deadline_miss_rate", "mean_latency", "p95_latency", "p99_latency",
    "mean_network_delay", "p95_network_delay", "mean_compute_wait",
    "total_objective", "total_routing_objective", "total_routing_gain",
    "mean_harmonic_opportunity", "max_link_utilisation", "mean_decision_time_ms", "runtime_s",
    "mean_reduced_dimension", "mean_full_dimension", "capacity_violations", "workflow_violations",
    "max_capacity_violation", "max_equality_violation", "max_workflow_violation",
    "algorithm_hash", "config_hash", "release_hash", "status", "error",
]


def _existing(path: Path) -> set[tuple[str, ...]]:
    if not path.exists():
        return set()
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    keys = [
        (r["scale"], r["scenario"], r["method"], r["seed"], r["algorithm_hash"], r["config_hash"], r["release_hash"])
        for r in rows
    ]
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"duplicate result keys in {path}")
    return set(keys)


def run_one(scale: str, scenario: str, method: str, seed: int, alg: str, cfg: str, rel: str) -> dict:
    plant, hot, meta = build_scenario_plant(scale, scenario, seed)
    tasks = generate_robust_tasks(plant, hot, scale, scenario, seed)
    eng = DynamicHarmonicOffloadingEngine(
        plant=plant,
        solver_mode=method,
        rng_seed=seed,
        **engine_kwargs(),
    )
    t0 = perf_counter()
    batches = eng.run(tasks)
    runtime = perf_counter() - t0
    met = summarise_dynamic_run(batches, plant)
    dec = [d for b in batches for d in b.decisions]
    return {
        "scale": scale, "scenario": scenario, "method": method, "seed": seed,
        "n_nodes": plant.n_nodes, "n_edges": plant.cx.n_edges, "n_faces": plant.cx.n_faces,
        "beta_1": met.beta_1, "failed_server": meta.failed_server,
        "degraded_edges": ";".join(map(str, meta.degraded_edges)), "topology_family": meta.topology_family,
        "n_tasks": met.n_tasks, "n_batches": met.n_batches,
        "deadline_miss_rate": met.deadline_miss_rate, "mean_latency": met.mean_latency,
        "p95_latency": met.p95_latency, "p99_latency": met.p99_latency,
        "mean_network_delay": met.mean_network_delay, "p95_network_delay": met.p95_network_delay,
        "mean_compute_wait": met.mean_compute_wait,
        "total_objective": float(sum(b.objective for b in batches)),
        "total_routing_objective": met.total_routing_objective,
        "total_routing_gain": met.total_routing_gain,
        "mean_harmonic_opportunity": met.mean_harmonic_opportunity,
        "max_link_utilisation": met.max_link_utilisation,
        "mean_decision_time_ms": met.mean_decision_time_ms, "runtime_s": runtime,
        "mean_reduced_dimension": met.mean_reduced_dimension,
        "mean_full_dimension": met.mean_full_dimension,
        "capacity_violations": met.capacity_violations,
        "workflow_violations": met.workflow_violations,
        "max_capacity_violation": float(max((b.capacity_violation for b in batches), default=0.0)),
        "max_equality_violation": float(max((b.equality_violation for b in batches), default=0.0)),
        "max_workflow_violation": float(max((d.workflow_violation for d in dec), default=0.0)),
        "algorithm_hash": alg, "config_hash": cfg, "release_hash": rel,
        "status": "ok", "error": "",
    }


def main() -> None:
    require_registered_environment("stage5b_run.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="stage5b_results/stage5b_confirmatory.csv")
    ap.add_argument("--scales", nargs="+", choices=tuple(SEEDS_BY_SCALE), default=list(SEEDS_BY_SCALE))
    ap.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--n30-seeds", nargs="+", type=int, default=list(SEEDS_BY_SCALE["N30"]))
    ap.add_argument("--n60-seeds", nargs="+", type=int, default=list(SEEDS_BY_SCALE["N60"]))
    ap.add_argument("--fail-fast", action="store_true")
    args = ap.parse_args()

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    alg, cfg, rel = algorithm_hash(), config_hash(), release_hash()
    existing = _existing(path)

    for scale in args.scales:
        seeds = args.n30_seeds if scale == "N30" else args.n60_seeds
        for scenario in args.scenarios:
            for seed in seeds:
                rows = []
                for method in args.methods:
                    key = (scale, scenario, method, str(seed), alg, cfg, rel)
                    if key in existing:
                        continue
                    try:
                        row = run_one(scale, scenario, method, seed, alg, cfg, rel)
                    except Exception as exc:
                        if args.fail_fast:
                            raise
                        traceback.print_exc()
                        row = {k: "" for k in FIELDS}
                        row.update({
                            "scale": scale, "scenario": scenario, "method": method, "seed": seed,
                            "algorithm_hash": alg, "config_hash": cfg, "release_hash": rel,
                            "status": "error", "error": f"{type(exc).__name__}: {exc}",
                        })
                    rows.append(row)
                if rows:
                    header = not path.exists()
                    with path.open("a", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=FIELDS)
                        if header:
                            w.writeheader()
                        w.writerows(rows)
                    print(scale, scenario, seed, sum(r["status"] == "ok" for r in rows), "/", len(rows), flush=True)


if __name__ == "__main__":
    main()

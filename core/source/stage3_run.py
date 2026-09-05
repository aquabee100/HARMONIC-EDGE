"""Run the frozen HARMONIC-COOP Stage-3 viability tranche."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from harmonic_coop import DynamicHarmonicOffloadingEngine, summarise_dynamic_run, harmonic_basis
from stage3_configs import (
    LOADS, METHODS, OVERLAPS, SCALES, SEEDS,
    build_stage3_plant, config_hash, engine_kwargs,
    generate_stage3_tasks, release_hash,
)
from harmonic_coop.registered_environment import require_registered_environment


def _existing_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = []
    for r in rows:
        keys.append((r["scale"], r["load"], r["overlap"], r["method"], r["seed"], r["config_hash"], r["release_hash"]))
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"duplicate rows already present in {path}")
    return set(keys)


def _row(scale: str, load: float, overlap: str, method: str, seed: int, plant, tasks, Hs, cfg_h: str, rel_h: str) -> dict:
    engine = DynamicHarmonicOffloadingEngine(
        plant,
        solver_mode=method,
        rng_seed=seed,
        precomputed_harmonic=Hs,
        **engine_kwargs(),
    )
    t0 = perf_counter()
    batches = engine.run(tasks)
    elapsed = perf_counter() - t0
    metrics = summarise_dynamic_run(batches, plant)
    decisions = [d for b in batches for d in b.decisions]

    all_flows = [np.abs(d.commodity_flow) for d in decisions]
    total_physical_load = float(sum(np.sum(x) for x in all_flows))
    max_wf = float(max((d.workflow_violation for d in decisions), default=0.0))
    total_objective = float(sum(b.objective for b in batches))
    max_cap = float(max((b.capacity_violation for b in batches), default=0.0))
    max_eq = float(max((b.equality_violation for b in batches), default=0.0))
    mean_coord = float(np.mean([b.coordinate_iterations for b in batches])) if batches else 0.0

    return {
        "scale": scale,
        "n_nodes": plant.n_nodes,
        "n_edges": plant.cx.n_edges,
        "n_faces": plant.cx.n_faces,
        "beta_1": metrics.beta_1,
        "beta_ratio": metrics.beta_1 / max(plant.cx.n_edges, 1),
        "load": load,
        "overlap": overlap,
        "method": method,
        "seed": seed,
        "n_tasks": metrics.n_tasks,
        "n_batches": metrics.n_batches,
        "deadline_miss_rate": metrics.deadline_miss_rate,
        "mean_latency": metrics.mean_latency,
        "mean_network_delay": metrics.mean_network_delay,
        "p95_network_delay": metrics.p95_network_delay,
        "mean_compute_wait": metrics.mean_compute_wait,
        "p50_latency": metrics.p50_latency,
        "p95_latency": metrics.p95_latency,
        "p99_latency": metrics.p99_latency,
        "total_objective": total_objective,
        "total_routing_objective": metrics.total_routing_objective,
        "total_routing_gain": metrics.total_routing_gain,
        "mean_harmonic_opportunity": metrics.mean_harmonic_opportunity,
        "total_physical_load": total_physical_load,
        "max_link_utilisation": metrics.max_link_utilisation,
        "mean_decision_time_ms": metrics.mean_decision_time_ms,
        "runtime_s": elapsed,
        "mean_reduced_dimension": metrics.mean_reduced_dimension,
        "mean_full_dimension": metrics.mean_full_dimension,
        "mean_coordinate_passes": mean_coord,
        "capacity_violations": metrics.capacity_violations,
        "workflow_violations": metrics.workflow_violations,
        "max_capacity_violation": max_cap,
        "max_equality_violation": max_eq,
        "max_workflow_violation": max_wf,
        "config_hash": cfg_h,
        "release_hash": rel_h,
        "status": "ok",
        "error": "",
    }


def main() -> None:
    require_registered_environment("stage3_run.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="stage3_results")
    ap.add_argument("--scales", nargs="+", choices=tuple(SCALES), default=list(SCALES))
    ap.add_argument("--loads", nargs="+", type=float, default=list(LOADS))
    ap.add_argument("--overlaps", nargs="+", choices=OVERLAPS, default=list(OVERLAPS))
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--fail-fast", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_h = config_hash()
    rel_h = release_hash()
    (out_dir / "stage3_config.json").write_text(
        json.dumps({"config_hash": cfg_h, "release_hash": rel_h}, indent=2),
        encoding="utf-8",
    )

    for scale in args.scales:
        path = out_dir / f"stage3_{scale}.csv"
        existing = _existing_keys(path)
        fieldnames = None
        for seed in args.seeds:
            seed_rows = []
            plant, hotspots = build_stage3_plant(scale, seed)
            Hs = harmonic_basis(plant.cx)
            for load in args.loads:
                for overlap in args.overlaps:
                    tasks = generate_stage3_tasks(plant, hotspots, scale, load, overlap, seed)
                    for method in args.methods:
                        key = (scale, str(load), overlap, method, str(seed), cfg_h, rel_h)
                        if key in existing:
                            continue
                        try:
                            row = _row(scale, load, overlap, method, seed, plant, tasks, Hs, cfg_h, rel_h)
                        except Exception as exc:
                            row = {
                                "scale": scale, "load": load, "overlap": overlap,
                                "method": method, "seed": seed,
                                "config_hash": cfg_h, "release_hash": rel_h,
                                "status": "error", "error": f"{type(exc).__name__}: {exc}",
                            }
                            if args.fail_fast:
                                raise
                            traceback.print_exc()
                        if fieldnames is None:
                            if row["status"] != "ok":
                                raise RuntimeError("first row failed; cannot establish CSV schema")
                            fieldnames = list(row.keys())
                        for k in fieldnames:
                            row.setdefault(k, "")
                        seed_rows.append(row)
            if seed_rows:
                write_header = not path.exists()
                with path.open("a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    if write_header:
                        w.writeheader()
                    w.writerows(seed_rows)
                ok_count = sum(r.get("status") == "ok" for r in seed_rows)
                print(f"{scale} seed={seed}: {ok_count}/{len(seed_rows)} rows ok", flush=True)


if __name__ == "__main__":
    main()

"""Run the Alibaba Stage-5C adapter calibration and small validation tranche."""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from harmonic_coop import (
    AlibabaTraceCatalog,
    TraceAwareDynamicEngine,
    harmonic_basis,
    summarise_dynamic_run,
)
from stage3_configs import build_stage3_plant, engine_kwargs
from harmonic_coop.final_policy import final_policy_kwargs
from stage5c_configs import (
    CALIBRATION_FACTORS,
    CALIBRATION_SEEDS,
    METHODS,
    SCALES,
    VALIDATION_SEEDS,
    config_hash,
    release_hash,
    replay_config,
    CALIBRATION_WORKFLOWS, MAX_BATCH_SPAN_S,
)
from harmonic_coop.registered_environment import require_registered_environment


def run_one(catalog, trace_dir, scale, seed, method, compression, max_workflows, selection_mode="contiguous", payload_multiplier=1.0):
    plant, _hotspots = build_stage3_plant(scale, seed)
    cfg = replay_config(time_compression=compression, max_workflows=max_workflows, selection_mode=selection_mode, payload_multiplier=payload_multiplier)
    tasks = catalog.make_tasks(plant, cfg)
    background = catalog.background_assignment(plant, seed)
    Hs = harmonic_basis(plant.cx)
    final_kw = final_policy_kwargs(method)
    engine = TraceAwareDynamicEngine(
        plant,
        solver_mode=method,
        rng_seed=seed,
        precomputed_harmonic=Hs,
        trace_background=background,
        time_compression=cfg.time_compression,
        min_headroom=cfg.min_headroom,
        max_batch_span_s=MAX_BATCH_SPAN_S,
        **engine_kwargs(),
        **final_kw,
    )
    t0 = perf_counter()
    batches = engine.run(tasks)
    runtime = perf_counter() - t0
    metrics = summarise_dynamic_run(batches, plant)
    decisions = [d for b in batches for d in b.decisions]
    return {
        "scale": scale,
        "seed": seed,
        "method": method,
        "time_compression": compression,
        "max_workflows": max_workflows,
        "n_trace_catalog_workflows": len(catalog.workflows),
        "n_tasks": metrics.n_tasks,
        "n_batches": metrics.n_batches,
        "selection_mode": selection_mode,
        "payload_multiplier": payload_multiplier,
        "n_nodes": plant.n_nodes,
        "n_edges": plant.cx.n_edges,
        "n_faces": plant.cx.n_faces,
        "beta_1": metrics.beta_1,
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
        "max_capacity_violation": max((b.capacity_violation for b in batches), default=0.0),
        "max_equality_violation": max((b.equality_violation for b in batches), default=0.0),
        "max_workflow_violation": max((d.workflow_violation for d in decisions), default=0.0),
        "config_hash": config_hash(),
        "release_hash": release_hash(),
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def choose_compression(rows: list[dict]) -> float:


    means = {}
    for factor in CALIBRATION_FACTORS:
        vals = [r["deadline_miss_rate"] for r in rows if r["time_compression"] == factor]
        means[factor] = float(np.mean(vals)) if vals else np.inf
    return min(means, key=lambda f: (abs(means[f] - 0.15), f))


def main() -> None:
    require_registered_environment("stage5c_run_validation.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", default="trace_data")
    ap.add_argument("--output-dir", default="stage5c_validation")
    ap.add_argument("--max-workflows", type=int, default=36)
    ap.add_argument("--skip-calibration", action="store_true")
    ap.add_argument("--compression", type=float, default=None)
    args = ap.parse_args()

    trace_dir = Path(args.trace_dir).resolve()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    catalog = AlibabaTraceCatalog.load(trace_dir)

    calibration_rows: list[dict] = []
    if not args.skip_calibration:
        for factor in CALIBRATION_FACTORS:
            for seed in CALIBRATION_SEEDS:
                row = run_one(catalog, trace_dir, "N30", seed, "particular", factor, CALIBRATION_WORKFLOWS, "contiguous")
                calibration_rows.append(row)
                print(f"calibration factor={factor:g} seed={seed} miss={row['deadline_miss_rate']:.3f}", flush=True)
        write_rows(out / "stage5c_calibration.csv", calibration_rows)
        chosen = choose_compression(calibration_rows)
    else:
        if args.compression is None:
            raise ValueError("--compression is required with --skip-calibration")
        chosen = float(args.compression)

    validation_rows: list[dict] = []
    for scale in SCALES:
        for seed in VALIDATION_SEEDS:
            for method in METHODS:
                row = run_one(catalog, trace_dir, scale, seed, method, chosen, args.max_workflows, "contiguous")
                validation_rows.append(row)
                print(
                    f"validation {scale} seed={seed} {method}: "
                    f"miss={row['deadline_miss_rate']:.3f}, p95={row['p95_latency']:.3f}, "
                    f"net={row['mean_network_delay']:.3f}",
                    flush=True,
                )
    write_rows(out / "stage5c_adapter_validation.csv", validation_rows)

    summary = {
        "selected_time_compression": chosen,
        "calibration_target_failure": 0.15,
        "max_workflows": args.max_workflows,
        "calibration_seeds": list(CALIBRATION_SEEDS),
        "validation_seeds": list(VALIDATION_SEEDS),
        "confirmatory_seeds_untouched": list(range(300, 330)),
        "config_hash": config_hash(),
        "release_hash": release_hash(),
    }
    (out / "stage5c_validation_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

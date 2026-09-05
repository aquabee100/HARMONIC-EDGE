from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from harmonic_coop import (
    DynamicHarmonicOffloadingEngine, Plant, Task, harmonic_basis,
    summarise_dynamic_run,
)
from harmonic_coop.final_policy import r5_final_policy_kwargs
from harmonic_coop.mechanism_controls import (
    active_overlap_score, graph_cycle_constrained_basis, projector_gap,
    registry_as_dicts, rotated_generic_nullspace, select_active_faces_by_overlap,
)
from stage3_configs import (
    SCALES, HORIZON, DEADLINE_FACTOR, COMPUTE_LOAD_SCALE, DATA_VOLUME_SCALE,
    build_stage3_plant, engine_kwargs, generate_stage3_tasks,
)
from harmonic_coop.registered_environment import require_registered_environment

EXCITATION = (0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30)
OVERLAP_LEVELS = ("low", "medium", "high")
CAPACITY_SCALES = (1.25, 1.00, 0.78)
BACKLOG_LEVELS = (0.0, 0.25, 0.75)


def _copy_plant(plant: Plant, *, link_scale: float = 1.0) -> Plant:
    return Plant(
        cx=plant.cx,
        server_speed=np.asarray(plant.server_speed, float).copy(),
        server_capacity=np.asarray(plant.server_capacity, float).copy(),
        link_capacity=link_scale * np.asarray(plant.link_capacity, float).copy(),
        workflows=list(plant.workflows),
        gateways=list(plant.gateways), servers=list(plant.servers),
    )


def _policy(method: str, timeline: str = "execution_only") -> dict:
    kw = dict(engine_kwargs())
    kw.update(r5_final_policy_kwargs(method, timeline_mode=timeline))
    return kw


def _signature(batches) -> tuple[str, str]:
    placements = [list(map(int, b.placement)) for b in batches]
    flow = np.concatenate([
        np.concatenate([np.round(np.asarray(d.commodity_flow, float), 10) for d in b.decisions])
        for b in batches
    ]) if batches else np.zeros(0)
    return json.dumps(placements, separators=(",", ":")), hashlib.sha256(flow.tobytes()).hexdigest()[:16]


def _run(plant: Plant, tasks: list[Task], seed: int, method: str, *, control_fraction: float,
         timeline: str = "execution_only", initial_backlog: float | None = None,
         basis=None, first_batch_only: bool = False) -> dict:
    H = harmonic_basis(plant.cx) if basis is None else basis
    kw = _policy(method, timeline)
    kw["control_fraction"] = float(control_fraction)
    eng = DynamicHarmonicOffloadingEngine(
        plant, solver_mode=method, rng_seed=seed, precomputed_harmonic=H, **kw
    )
    ordered = sorted(tasks, key=lambda t: (t.arrival, t.task_id))
    if initial_backlog is not None and ordered:
        first = ordered[: eng.batch_size]
        t = max(float(x.arrival) for x in first)
        rng = np.random.default_rng(9_100_000 + seed + int(1000 * initial_backlog))
        eng._link_available = t + float(initial_backlog) * rng.uniform(0.75, 1.25, size=plant.cx.n_edges)
    t0 = perf_counter()
    batches = [eng.decide_batch(ordered[: eng.batch_size])] if first_batch_only else eng.run(ordered)
    elapsed = perf_counter() - t0
    m = summarise_dynamic_run(batches, plant)
    psig, fsig = _signature(batches)
    return {
        "method": method, "n_tasks": m.n_tasks, "n_batches": m.n_batches,
        "miss": m.execution_deadline_miss_rate, "p95": m.execution_p95_latency,
        "mean": m.execution_mean_latency, "network_delay": m.mean_network_delay,
        "score": float(sum(b.realised_objective for b in batches)),
        "decision_ms": m.mean_decision_time_ms, "routing_gain": m.total_routing_gain,
        "opportunity": m.mean_harmonic_opportunity,
        "capacity_violations": m.capacity_violations,
        "workflow_violations": m.workflow_violations,
        "placement_signature": psig, "flow_signature": fsig,
        "mean_shortlist_size": float(np.mean([b.screen_shortlist_size for b in batches])) if batches else 0.0,
        "fraction_shortlist3": float(np.mean([b.screen_shortlist_size == 3 for b in batches])) if batches else 0.0,
        "elapsed_s": elapsed,
        "max_capacity_violation": float(max((b.capacity_violation for b in batches), default=0.0)),
        "max_equality_violation": float(max((b.equality_violation for b in batches), default=0.0)),
    }


def _overlap_tasks(plant: Plant, active_ids: tuple[int, ...], scale: str, seed: int) -> list[Task]:
    spec = SCALES[scale]
    rng = np.random.default_rng(8_200_000 + seed + 17 * spec.n_nodes)
    arrivals = np.sort(rng.uniform(0.0, HORIZON, size=spec.n_tasks))
    median_speed = float(np.median(plant.server_speed[plant.servers]))
    median_link = float(np.median(plant.link_capacity))
    server_set = set(plant.servers)
    tasks = []


    face_slots = rng.integers(0, len(active_ids), size=spec.n_tasks)
    for k, arrival in enumerate(arrivals):
        wf = int(active_ids[int(face_slots[k])])
        face = plant.workflows[wf]
        stages = len(face)
        stage_load = COMPUTE_LOAD_SCALE * 1.2 * rng.uniform(0.8, 1.6, size=stages)
        data_size = DATA_VOLUME_SCALE * 1.2 * rng.uniform(0.25, 0.8, size=stages)
        origin = next((v for v in face if v not in server_set), plant.gateways[0])
        expected_compute = float(np.sum(stage_load)) / max(median_speed, 1e-9)
        expected_network = 2.5 * float(data_size[0]) / max(median_link, 1e-9)
        deadline = float(arrival + DEADLINE_FACTOR * (expected_compute + expected_network + 0.6))
        tasks.append(Task(k, wf, float(arrival), deadline, stage_load, data_size, int(origin)))
    return tasks


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main() -> None:
    require_registered_environment("r5a4_mechanism_sweeps.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="results/r5a4")
    ap.add_argument("--seed-start", type=int, default=800)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--pressure-seed-start", type=int, default=820)
    ap.add_argument("--coordinate-seed-start", type=int, default=840)
    ap.add_argument("--skip-excitation", action="store_true")
    ap.add_argument("--skip-overlap", action="store_true")
    ap.add_argument("--skip-pressure", action="store_true")
    ap.add_argument("--skip-coordinate", action="store_true")
    args = ap.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)


    provenance = registry_as_dicts()
    write_csv(out / "workflow_provenance_registry.csv", provenance)
    (out / "workflow_provenance_registry.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    if not args.skip_excitation:
        excitation_rows = []
        for scale in ("N30", "N60"):
            fractions = EXCITATION if scale == "N30" else (0.0, 0.05, 0.15, 0.30)
            for seed in range(args.seed_start, args.seed_start + args.n_seeds):
                base, hot = build_stage3_plant(scale, seed)
                tasks = generate_stage3_tasks(base, hot, scale, 1.2, "high", seed)
                for frac in fractions:
                    for method in ("particular", "harmonic"):
                        row = _run(_copy_plant(base), tasks, seed, method, control_fraction=frac)
                        row.update({"axis": "excitation", "scale": scale, "seed": seed, "control_fraction": frac})
                        excitation_rows.append(row)
                print("EXCITATION", scale, seed, flush=True)
        write_csv(out / "excitation_sweep.csv", excitation_rows)

    if not args.skip_overlap:
        overlap_rows = []
        for scale in ("N30", "N60"):
            for seed in range(args.seed_start, args.seed_start + args.n_seeds):
                base, _hot = build_stage3_plant(scale, seed)
                sets = select_active_faces_by_overlap(base.cx, 4)
                for level in OVERLAP_LEVELS:
                    ids = sets[level]
                    tasks = _overlap_tasks(base, ids, scale, seed)
                    overlap = active_overlap_score(base.cx, ids)
                    for method in ("particular", "harmonic"):
                        row = _run(_copy_plant(base), tasks, seed, method, control_fraction=0.15)
                        row.update({
                            "axis": "active_face_overlap", "scale": scale, "seed": seed,
                            "overlap_level": level, "active_face_ids": ";".join(map(str, ids)),
                            "shared_edge_score": overlap,
                        })
                        overlap_rows.append(row)
                print("OVERLAP", scale, seed, flush=True)
        write_csv(out / "active_face_overlap_sweep.csv", overlap_rows)

    if not args.skip_pressure:
        pressure_rows = []
        for seed in range(args.pressure_seed_start, args.pressure_seed_start + args.n_seeds):
            base, hot = build_stage3_plant("N30", seed)
            tasks = generate_stage3_tasks(base, hot, "N30", 1.2, "high", seed)
            for cap_scale in CAPACITY_SCALES:
                for backlog in BACKLOG_LEVELS:
                    for method in ("particular", "harmonic"):
                        row = _run(
                            _copy_plant(base, link_scale=cap_scale), tasks, seed, method,
                            control_fraction=0.15, initial_backlog=backlog, first_batch_only=True,
                        )
                        row.update({
                            "axis": "pressure_map", "scale": "N30_first_batch", "seed": seed,
                            "capacity_scale": cap_scale, "initial_backlog_s": backlog,
                        })
                        pressure_rows.append(row)
            print("PRESSURE", seed, flush=True)
        write_csv(out / "capacity_backlog_map.csv", pressure_rows)

    if not args.skip_coordinate:
        coordinate_rows = []
        for scale in ("N30", "N60"):
            for seed in range(args.coordinate_seed_start, args.coordinate_seed_start + args.n_seeds):
                base, hot = build_stage3_plant(scale, seed)
                tasks = generate_stage3_tasks(base, hot, scale, 1.2, "high", seed)
                direct = harmonic_basis(base.cx)
                bases = {
                    "harmonic": direct,
                    "generic_rotated": rotated_generic_nullspace(base.cx, seed),
                    "graph_cycle_constrained": graph_cycle_constrained_basis(base.cx),
                }
                for name, basis in bases.items():
                    row = _run(_copy_plant(base), tasks, seed, "harmonic", control_fraction=0.15, basis=basis)
                    row.update({
                        "axis": "coordinate_control", "scale": scale, "seed": seed,
                        "coordinate_basis": name, "beta_1": basis.beta_1,
                        "projector_gap_to_harmonic": projector_gap(direct, basis),
                    })
                    coordinate_rows.append(row)
                print("COORD", scale, seed, flush=True)
        write_csv(out / "coordinate_controls.csv", coordinate_rows)


if __name__ == "__main__":
    main()

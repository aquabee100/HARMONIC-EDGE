"""R4-A3 fixed-one-skeleton and graph-matched face-attachment controls.

The experiment freezes the graph, resources, task states, and algorithm, then
varies only the number/attachment of operational faces.  Mismatched face
controls are evaluated both against their internally applied equality targets
and against the independently registered workflow targets.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import argparse
import csv
import hashlib
import json
import os

import numpy as np

from harmonic_coop import (
    CellComplex,
    Plant,
    Task,
    DynamicHarmonicOffloadingEngine,
    harmonic_basis,
    summarise_dynamic_run,
)
from harmonic_coop.multicommodity import commodity_from_source_sink, particular_flows
from stage3_configs import engine_kwargs
from topology_controls import build_control_plant, generate_control_tasks
from harmonic_coop.registered_environment import require_registered_environment

SCALE = "N30"
SEEDS = tuple(range(500, 530))
METHODS = ("particular", "harmonic")
CONDITIONS = (
    "beta0",
    "registered_beta5",
    "beta10",
    "beta15",
    "label_permuted_beta5",
    "rotated_beta5",
)
LABEL_DERANGEMENT = {0: 3, 1: 2, 2: 1, 3: 0}
SEARCH_TOL = 1e-3
FINAL_TOL = 2e-5
RESIDUAL_TOL = 2e-6

RUN_FIELDS = [
    "condition", "method", "seed", "n_nodes", "n_edges", "n_faces",
    "rank_B2", "ordinary_cycle_rank", "beta_1", "face_size_multiset",
    "b1_hash", "b2_hash", "harmonic_projector_hash", "active_gram_hash",
    "edge_face_degree_multiset_hash", "resource_hash", "base_task_hash",
    "applied_workflow_map", "n_tasks", "n_batches",
    "execution_deadline_miss_rate", "execution_p95_latency",
    "execution_mean_latency", "execution_mean_network_delay",
    "wall_deadline_miss_rate", "wall_p95_latency", "wall_mean_latency",
    "mean_decision_time_ms", "mean_routing_solve_time_ms", "basis_time_ms",
    "mean_harmonic_opportunity", "total_routing_objective",
    "total_routing_gain", "mean_alpha_norm", "max_alpha_norm",
    "capacity_violations", "workflow_violations",
    "registered_intended_violations", "registered_intended_violation_rate",
    "max_registered_intended_residual", "mean_registered_intended_residual",
    "max_capacity_violation", "max_equality_violation", "elapsed_s",
    "config_hash", "release_hash", "status", "error",
]

DECISION_FIELDS = [
    "condition", "method", "seed", "task_id", "original_workflow_id",
    "applied_workflow_id", "origin", "server", "deadline", "arrival",
    "execution_latency", "wall_latency", "execution_network_delay",
    "wall_network_delay", "met_deadline_execution", "met_deadline_wall",
    "alpha_norm", "applied_workflow_residual", "registered_intended_residual",
    "flow_l1", "flow_l2", "flow_hash", "flow_json",
]


def _hash_array(x: np.ndarray, decimals: int = 12) -> str:
    a = np.asarray(x, float)
    a = np.round(a, decimals=decimals)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def _hash_json(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _task_hash(tasks: list[Task]) -> str:
    payload = []
    for t in tasks:
        payload.append({
            "task_id": int(t.task_id),
            "workflow_id": int(t.workflow_id),
            "arrival": round(float(t.arrival), 12),
            "deadline": round(float(t.deadline), 12),
            "origin": int(t.origin),
            "stage_load": np.round(np.asarray(t.stage_load, float), 12).tolist(),
            "data_size": np.round(np.asarray(t.data_size, float), 12).tolist(),
        })
    return _hash_json(payload)


def _resource_hash(plant: Plant) -> str:
    return _hash_json({
        "server_speed": np.round(plant.server_speed, 12).tolist(),
        "server_capacity": np.round(plant.server_capacity, 12).tolist(),
        "link_capacity": np.round(plant.link_capacity, 12).tolist(),
        "servers": [int(x) for x in plant.servers],
        "gateways": [int(x) for x in plant.gateways],
    })


def _rotate_node(v: int, rows: int = 5, cols: int = 6) -> int:
    r, c = divmod(int(v), cols)
    return (rows - 1 - r) * cols + (cols - 1 - c)


def _rotated_plant(registered: Plant) -> Plant:
    faces = [tuple(_rotate_node(v) for v in face) for face in registered.cx.faces]
    cx = CellComplex(registered.n_nodes, list(registered.cx.edges), faces)
    cx.check_chain_complex()
    return Plant(
        cx=cx,
        server_speed=registered.server_speed.copy(),
        server_capacity=registered.server_capacity.copy(),
        link_capacity=registered.link_capacity.copy(),
        workflows=faces[:4],
        gateways=list(registered.gateways),
        servers=list(registered.servers),
    )


def _condition(seed: int, condition: str):

    registered, intended_cx = build_control_plant(SCALE, seed, 5, "operational")
    original_tasks = generate_control_tasks(registered, SCALE, seed)

    if condition == "beta0":
        plant, _ = build_control_plant(SCALE, seed, 0, "operational")
        applied_tasks = original_tasks
        workflow_map = {i: i for i in range(4)}
    elif condition == "registered_beta5":
        plant = registered
        applied_tasks = original_tasks
        workflow_map = {i: i for i in range(4)}
    elif condition == "beta10":
        plant, _ = build_control_plant(SCALE, seed, 10, "operational")
        applied_tasks = original_tasks
        workflow_map = {i: i for i in range(4)}
    elif condition == "beta15":
        plant, _ = build_control_plant(SCALE, seed, 15, "operational")
        applied_tasks = original_tasks
        workflow_map = {i: i for i in range(4)}
    elif condition == "label_permuted_beta5":
        plant = registered
        applied_tasks = [replace(t, workflow_id=LABEL_DERANGEMENT[int(t.workflow_id)]) for t in original_tasks]
        workflow_map = dict(LABEL_DERANGEMENT)
    elif condition == "rotated_beta5":
        plant = _rotated_plant(registered)
        applied_tasks = original_tasks
        workflow_map = {i: i for i in range(4)}
    else:
        raise ValueError(condition)

    return plant, applied_tasks, registered, original_tasks, intended_cx, workflow_map


def _config_payload():
    return {
        "scale": SCALE,
        "seeds": SEEDS,
        "methods": METHODS,
        "conditions": CONDITIONS,
        "label_derangement": LABEL_DERANGEMENT,
        "search_tol": SEARCH_TOL,
        "final_tol": FINAL_TOL,
        "residual_tol": RESIDUAL_TOL,
        "engine": engine_kwargs(),
        "timeline_mode": "execution_only",
        "particular_screened_placement": True,
        "preregistration_sha256": "8642e05fdd2e189d4312697e8110fdf33a33bb3b026519466fd6328e5a48a98c",
    }


def config_hash() -> str:
    return _hash_json(_config_payload())


def release_hash(root: Path) -> str:
    paths = sorted((root / "harmonic_coop").glob("*.py"))
    paths += [root / "topology_controls.py", root / "r4a3_face_controls.py"]
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _intended_target(intended_cx: CellComplex, task: Task, server: int, control_fraction: float):
    vol = float(max(np.asarray(task.data_size, float)[0], 1e-6))
    return commodity_from_source_sink(
        intended_cx,
        source=int(task.origin),
        sink=int(server),
        volume=vol,
        workflow_face=int(task.workflow_id),
        workflow_magnitude=control_fraction * vol,
        name=f"task-{task.task_id}",
    )


def _run_one(job):
    root_s, condition, method, seed = job
    root = Path(root_s)
    started = perf_counter()
    try:
        plant, tasks, registered, original_tasks, intended_cx, workflow_map = _condition(seed, condition)
        original_by_id = {int(t.task_id): t for t in original_tasks}
        applied_by_id = {int(t.task_id): t for t in tasks}

        t_basis = perf_counter()
        Hs = harmonic_basis(plant.cx)
        basis_time_ms = 1000.0 * (perf_counter() - t_basis)
        kwargs = dict(engine_kwargs())
        engine = DynamicHarmonicOffloadingEngine(
            plant,
            solver_mode=method,
            precomputed_harmonic=Hs,
            timeline_mode="execution_only",
            search_solver_tol=SEARCH_TOL,
            final_solver_tol=FINAL_TOL,
            particular_screened_placement=(method == "harmonic"),
            pairwise_refinement=True,
            max_pairwise_passes=2,
            rng_seed=seed,
            **kwargs,
        )
        batches = engine.run(tasks)
        metrics = summarise_dynamic_run(batches, plant)

        alpha_norms: list[float] = []
        intended_residuals: list[float] = []
        decision_rows: list[dict] = []
        for batch in batches:
            batch_tasks = [applied_by_id[int(tid)] for tid in batch.task_ids]
            commodities = []
            for task, server in zip(batch_tasks, batch.placement):
                vol = float(max(np.asarray(task.data_size, float)[0], 1e-6))
                commodities.append(commodity_from_source_sink(
                    plant.cx,
                    source=int(task.origin),
                    sink=int(server),
                    volume=vol,
                    workflow_face=(int(task.workflow_id) if int(task.workflow_id) < plant.cx.n_faces else None),
                    workflow_magnitude=kwargs["control_fraction"] * vol,
                    name=f"task-{task.task_id}",
                ))
            xp = particular_flows(plant.cx, commodities)
            dec_by_id = {int(d.task_id): d for d in batch.decisions}
            for local_idx, task in enumerate(batch_tasks):
                d = dec_by_id[int(task.task_id)]
                flow = np.asarray(d.commodity_flow, float)
                alpha = Hs.H.T @ (flow - xp[local_idx]) if Hs.beta_1 else np.zeros(0)
                alpha_norm = float(np.linalg.norm(alpha))
                original_task = original_by_id[int(task.task_id)]
                intended_com = _intended_target(
                    intended_cx, original_task, int(d.server), kwargs["control_fraction"]
                )
                target = np.zeros(intended_cx.n_faces) if intended_com.c is None else intended_com.c
                intended_res = float(np.linalg.norm(intended_cx.B2.T @ flow - target))
                alpha_norms.append(alpha_norm)
                intended_residuals.append(intended_res)
                flow_round = np.round(flow, 12)
                decision_rows.append({
                    "condition": condition,
                    "method": method,
                    "seed": seed,
                    "task_id": int(task.task_id),
                    "original_workflow_id": int(original_task.workflow_id),
                    "applied_workflow_id": int(task.workflow_id),
                    "origin": int(task.origin),
                    "server": int(d.server),
                    "deadline": float(d.deadline),
                    "arrival": float(d.arrival),
                    "execution_latency": float(d.execution_latency),
                    "wall_latency": float(d.wall_latency),
                    "execution_network_delay": float(d.execution_network_delay),
                    "wall_network_delay": float(d.wall_network_delay),
                    "met_deadline_execution": int(bool(d.met_deadline_execution)),
                    "met_deadline_wall": int(bool(d.met_deadline_wall)),
                    "alpha_norm": alpha_norm,
                    "applied_workflow_residual": float(d.workflow_violation),
                    "registered_intended_residual": intended_res,
                    "flow_l1": float(np.linalg.norm(flow, 1)),
                    "flow_l2": float(np.linalg.norm(flow)),
                    "flow_hash": hashlib.sha256(flow_round.tobytes()).hexdigest()[:16],
                    "flow_json": json.dumps(flow_round.tolist(), separators=(",", ":")),
                })

        B2 = plant.cx.B2
        rank_b2 = int(np.linalg.matrix_rank(B2, tol=1e-9)) if B2.size else 0
        active = B2[:, :min(4, plant.cx.n_faces)]
        active_gram = active.T @ active
        edge_face_degree_multiset = sorted(np.sum(np.abs(B2) > 0, axis=1).astype(int).tolist()) if B2.size else [0] * plant.cx.n_edges
        Hproj = Hs.H @ Hs.H.T if Hs.beta_1 else np.zeros((plant.cx.n_edges, plant.cx.n_edges))
        run_row = {
            "condition": condition,
            "method": method,
            "seed": seed,
            "n_nodes": plant.n_nodes,
            "n_edges": plant.cx.n_edges,
            "n_faces": plant.cx.n_faces,
            "rank_B2": rank_b2,
            "ordinary_cycle_rank": plant.cx.n_edges - plant.n_nodes + 1,
            "beta_1": Hs.beta_1,
            "face_size_multiset": json.dumps(sorted(len(f) for f in plant.cx.faces)),
            "b1_hash": _hash_array(plant.cx.B1),
            "b2_hash": _hash_array(plant.cx.B2),
            "harmonic_projector_hash": _hash_array(Hproj),
            "active_gram_hash": _hash_array(active_gram),
            "edge_face_degree_multiset_hash": _hash_json(edge_face_degree_multiset),
            "resource_hash": _resource_hash(plant),
            "base_task_hash": _task_hash(original_tasks),
            "applied_workflow_map": json.dumps(workflow_map, sort_keys=True),
            "n_tasks": metrics.n_tasks,
            "n_batches": metrics.n_batches,
            "execution_deadline_miss_rate": metrics.execution_deadline_miss_rate,
            "execution_p95_latency": metrics.execution_p95_latency,
            "execution_mean_latency": metrics.execution_mean_latency,
            "execution_mean_network_delay": float(np.mean([d.execution_network_delay for b in batches for d in b.decisions])),
            "wall_deadline_miss_rate": metrics.wall_deadline_miss_rate,
            "wall_p95_latency": metrics.wall_p95_latency,
            "wall_mean_latency": metrics.wall_mean_latency,
            "mean_decision_time_ms": metrics.mean_decision_time_ms,
            "mean_routing_solve_time_ms": metrics.mean_routing_solve_time_ms,
            "basis_time_ms": basis_time_ms,
            "mean_harmonic_opportunity": metrics.mean_harmonic_opportunity,
            "total_routing_objective": metrics.total_routing_objective,
            "total_routing_gain": metrics.total_routing_gain,
            "mean_alpha_norm": float(np.mean(alpha_norms)) if alpha_norms else 0.0,
            "max_alpha_norm": float(np.max(alpha_norms)) if alpha_norms else 0.0,
            "capacity_violations": metrics.capacity_violations,
            "workflow_violations": metrics.workflow_violations,
            "registered_intended_violations": int(np.sum(np.asarray(intended_residuals) > RESIDUAL_TOL)),
            "registered_intended_violation_rate": float(np.mean(np.asarray(intended_residuals) > RESIDUAL_TOL)),
            "max_registered_intended_residual": float(np.max(intended_residuals)) if intended_residuals else 0.0,
            "mean_registered_intended_residual": float(np.mean(intended_residuals)) if intended_residuals else 0.0,
            "max_capacity_violation": max((float(b.capacity_violation) for b in batches), default=0.0),
            "max_equality_violation": max((float(b.equality_violation) for b in batches), default=0.0),
            "elapsed_s": perf_counter() - started,
            "config_hash": config_hash(),
            "release_hash": release_hash(root),
            "status": "ok",
            "error": "",
        }
        return run_row, decision_rows
    except Exception as exc:
        return ({
            "condition": condition, "method": method, "seed": seed,
            "status": "error", "error": f"{type(exc).__name__}: {exc}",
            "config_hash": config_hash(), "release_hash": release_hash(root),
        }, [])


def main():
    require_registered_environment("r4a3_face_controls.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="results/r4a3_face_controls")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    outdir = root / args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(root), c, m, s) for c in CONDITIONS for m in METHODS for s in SEEDS]
    run_rows, decision_rows = [], []
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_run_one, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            row, drows = fut.result()
            run_rows.append(row)
            decision_rows.extend(drows)
            if i % 20 == 0 or i == len(jobs):
                print(f"completed {i}/{len(jobs)}", flush=True)
    run_rows.sort(key=lambda r: (r["condition"], r["method"], int(r["seed"])))
    decision_rows.sort(key=lambda r: (r["condition"], r["method"], int(r["seed"]), int(r["task_id"])))
    with (outdir / "r4a3_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(run_rows)
    with (outdir / "r4a3_decisions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DECISION_FIELDS)
        w.writeheader(); w.writerows(decision_rows)
    meta = {
        "rows": len(run_rows), "decision_rows": len(decision_rows),
        "jobs": len(jobs), "elapsed_s": perf_counter() - t0,
        "config": _config_payload(), "config_hash": config_hash(),
        "release_hash": release_hash(root),
    }
    (outdir / "r4a3_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

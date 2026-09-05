"""Topology-controlled evaluation for frozen HARMONIC-COOP v3.

Controls:
1. fixed N=30, nested operational faces, beta1 in {0,5,10,15};
2. fixed beta1=5, N in {30,42,60};
3. B2 removal at N=30 using the same graph/resources/tasks;
4. beta1=0 exact collapse.

All task-generating workflow faces are held fixed and placed first in B2.
Additional faces are background operational constraints and are nested, so
changing beta1 does not change the tasks, graph, capacities, servers, or costs.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
from time import perf_counter

import numpy as np

from harmonic_coop import (
    CellComplex,
    Plant,
    Task,
    DynamicHarmonicOffloadingEngine,
    harmonic_basis,
    summarise_dynamic_run,
)
from harmonic_coop.multicommodity import commodity_from_source_sink
from stage3_configs import (
    BATCH_SIZE,
    ROUTING_WINDOW,
    CANDIDATE_POOL,
    MAX_COORDINATE_PASSES,
    HORIZON,
    DEADLINE_FACTOR,
    LINK_CAPACITY_SCALE,
    COMPUTE_LOAD_SCALE,
    DATA_VOLUME_SCALE,
    engine_kwargs,
)
from harmonic_coop.registered_environment import require_registered_environment


@dataclass(frozen=True)
class ControlScale:
    name: str
    rows: int
    cols: int
    n_servers: int
    n_tasks: int = 18

    @property
    def n_nodes(self) -> int:
        return self.rows * self.cols


SCALES = {
    "N30": ControlScale("N30", 5, 6, 6),
    "N42": ControlScale("N42", 6, 7, 8),
    "N60": ControlScale("N60", 6, 10, 10),
}
ACTIVE_WORKFLOWS = 4
HOT_WORKFLOWS = (0, 1)
LOAD = 1.0
OVERLAP = "high"
SEEDS = tuple(range(10))
METHODS = ("particular", "harmonic")



CONDITIONS = (
    ("N30", 0, "operational"),
    ("N30", 5, "operational"),
    ("N30", 10, "operational"),
    ("N30", 15, "operational"),
    ("N42", 5, "operational"),
    ("N60", 5, "operational"),
    ("N30", None, "no_faces"),
)

FIELDS = [
    "scale", "n_nodes", "n_edges", "n_faces", "target_beta_1", "beta_1",
    "beta_ratio", "face_mode", "method", "seed", "load", "overlap",
    "n_tasks", "deadline_miss_rate", "p50_latency", "p95_latency",
    "p99_latency", "mean_latency", "mean_network_delay", "p95_network_delay",
    "mean_compute_wait", "total_objective", "total_routing_objective",
    "total_routing_gain", "mean_harmonic_opportunity", "max_link_utilisation",
    "mean_decision_time_ms", "mean_reduced_dimension", "mean_full_dimension",
    "capacity_violations", "workflow_violations", "intended_workflow_violations",
    "max_intended_workflow_residual", "elapsed_s", "config_hash", "release_hash",
]


def _grid(rows: int, cols: int):
    def nid(r: int, c: int) -> int:
        return r * cols + c
    edges = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append((nid(r, c), nid(r, c + 1)))
            if r + 1 < rows:
                edges.append((nid(r, c), nid(r + 1, c)))
    cells = [
        (nid(r, c), nid(r, c + 1), nid(r + 1, c + 1), nid(r + 1, c))
        for r in range(rows - 1) for c in range(cols - 1)
    ]
    coords = [(r, c) for r in range(rows - 1) for c in range(cols - 1)]
    return edges, cells, coords


def _master_face_order(spec: ControlScale, seed: int):
    edges, cells, coords = _grid(spec.rows, spec.cols)


    active_candidates = [
        i for i, (r, c) in enumerate(coords)
        if r < min(2, spec.rows - 1) and c < min(2, spec.cols - 1)
    ]
    if len(active_candidates) < ACTIVE_WORKFLOWS:
        active_candidates = list(range(ACTIVE_WORKFLOWS))
    active_idx = active_candidates[:ACTIVE_WORKFLOWS]
    remaining = [i for i in range(len(cells)) if i not in active_idx]
    rng = np.random.default_rng(31_000 + seed + 113 * spec.n_nodes)
    filler = [int(i) for i in rng.permutation(remaining)]
    order = active_idx + filler
    return edges, cells, order


def build_control_plant(scale: str, seed: int, target_beta: int | None, face_mode: str):
    spec = SCALES[scale]
    edges, cells, order = _master_face_order(spec, seed)
    cycle_rank = len(edges) - spec.n_nodes + 1
    if cycle_rank != len(cells):
        raise AssertionError("grid cycle rank mismatch")

    active_faces = [cells[i] for i in order[:ACTIVE_WORKFLOWS]]
    if face_mode == "no_faces":
        faces = []
    elif face_mode == "operational":
        if target_beta is None or not (0 <= target_beta <= cycle_rank - ACTIVE_WORKFLOWS):
            raise ValueError(f"invalid target beta={target_beta} for {scale}")
        n_faces = cycle_rank - target_beta
        faces = [cells[i] for i in order[:n_faces]]
    else:
        raise ValueError(face_mode)

    cx = CellComplex(spec.n_nodes, edges, faces)
    cx.check_chain_complex()
    beta = harmonic_basis(cx).beta_1
    expected = cycle_rank if face_mode == "no_faces" else int(target_beta)
    if beta != expected:
        raise AssertionError(f"requested beta={expected}, obtained {beta}")


    rng = np.random.default_rng(10_000 + seed + 101 * spec.n_nodes)
    eligible = np.arange(spec.cols, spec.n_nodes)
    servers = sorted(int(x) for x in rng.choice(eligible, spec.n_servers, replace=False))
    gateways = [i for i in range(spec.n_nodes) if i not in servers]
    server_speed = np.full(spec.n_nodes, 0.45)
    server_speed[servers] = rng.uniform(1.0, 2.0, size=len(servers))
    server_capacity = np.full(spec.n_nodes, 100.0)
    server_capacity[servers] = rng.uniform(50.0, 80.0, size=len(servers))
    link_capacity = LINK_CAPACITY_SCALE * rng.uniform(3.0, 6.0, size=cx.n_edges)
    plant = Plant(
        cx=cx,
        server_speed=server_speed,
        server_capacity=server_capacity,
        link_capacity=link_capacity,


        workflows=active_faces,
        gateways=gateways,
        servers=servers,
    )
    intended_cx = CellComplex(spec.n_nodes, edges, active_faces)
    intended_cx.check_chain_complex()
    return plant, intended_cx


def generate_control_tasks(plant: Plant, scale: str, seed: int) -> list[Task]:
    spec = SCALES[scale]
    rng = np.random.default_rng(20_000 + seed + int(100 * LOAD) + 17 * spec.n_nodes)
    arrivals = np.sort(rng.uniform(0.0, HORIZON, size=spec.n_tasks))
    probs = np.full(ACTIVE_WORKFLOWS, (1.0 - 0.85) / ACTIVE_WORKFLOWS)
    probs[list(HOT_WORKFLOWS)] += 0.85 / len(HOT_WORKFLOWS)
    probs /= probs.sum()
    median_speed = float(np.median(plant.server_speed[plant.servers]))
    median_link = float(np.median(plant.link_capacity))
    server_set = set(plant.servers)
    tasks = []
    for k, arrival in enumerate(arrivals):
        wf = int(rng.choice(ACTIVE_WORKFLOWS, p=probs))
        face = plant.workflows[wf]
        stages = len(face)
        stage_load = COMPUTE_LOAD_SCALE * LOAD * rng.uniform(0.8, 1.6, size=stages)
        data_size = DATA_VOLUME_SCALE * LOAD * rng.uniform(0.25, 0.8, size=stages)
        origin = next((v for v in face if v not in server_set), plant.gateways[0])
        expected_compute = float(np.sum(stage_load)) / max(median_speed, 1e-9)
        expected_network = 2.5 * float(data_size[0]) / max(median_link, 1e-9)
        deadline = float(arrival + DEADLINE_FACTOR * (expected_compute + expected_network + 0.6))
        tasks.append(Task(k, wf, float(arrival), deadline, stage_load, data_size, int(origin)))
    return tasks


def config_payload():
    return {
        "conditions": CONDITIONS,
        "seeds": SEEDS,
        "methods": METHODS,
        "active_workflows": ACTIVE_WORKFLOWS,
        "hot_workflows": HOT_WORKFLOWS,
        "load": LOAD,
        "overlap": OVERLAP,
        "scales": {k: vars(v) for k, v in SCALES.items()},
        "engine": engine_kwargs(),
    }


def config_hash():
    raw = json.dumps(config_payload(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def release_hash(root: Path):
    paths = sorted((root / "harmonic_coop").glob("*.py")) + [root / "topology_controls.py"]
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def intended_workflow_residuals(decisions, tasks, intended_cx: CellComplex, control_fraction: float):
    by_id = {t.task_id: t for t in tasks}
    vals = []
    for d in decisions:
        t = by_id[d.task_id]
        vol = float(max(np.asarray(t.data_size, float)[0], 1e-6))
        com = commodity_from_source_sink(
            intended_cx,
            source=t.origin,
            sink=int(d.server),
            volume=vol,
            workflow_face=t.workflow_id,
            workflow_magnitude=control_fraction * vol,
            name=f"task-{t.task_id}",
        )
        target = np.zeros(intended_cx.n_faces) if com.c is None else com.c
        vals.append(float(np.linalg.norm(intended_cx.B2.T @ d.commodity_flow - target)))
    return vals


def run_one(args):
    root_s, scale, target_beta, face_mode, method, seed = args
    root = Path(root_s)
    plant, intended_cx = build_control_plant(scale, seed, target_beta, face_mode)
    tasks = generate_control_tasks(plant, scale, seed)
    Hs = harmonic_basis(plant.cx)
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
    intended = intended_workflow_residuals(
        decisions, tasks, intended_cx, engine_kwargs()["control_fraction"]
    )
    return {
        "scale": scale,
        "n_nodes": plant.n_nodes,
        "n_edges": plant.cx.n_edges,
        "n_faces": plant.cx.n_faces,
        "target_beta_1": "" if target_beta is None else target_beta,
        "beta_1": metrics.beta_1,
        "beta_ratio": metrics.beta_1 / plant.cx.n_edges,
        "face_mode": face_mode,
        "method": method,
        "seed": seed,
        "load": LOAD,
        "overlap": OVERLAP,
        "n_tasks": metrics.n_tasks,
        "deadline_miss_rate": metrics.deadline_miss_rate,
        "p50_latency": metrics.p50_latency,
        "p95_latency": metrics.p95_latency,
        "p99_latency": metrics.p99_latency,
        "mean_latency": metrics.mean_latency,
        "mean_network_delay": metrics.mean_network_delay,
        "p95_network_delay": metrics.p95_network_delay,
        "mean_compute_wait": metrics.mean_compute_wait,
        "total_objective": float(sum(b.objective for b in batches)),
        "total_routing_objective": metrics.total_routing_objective,
        "total_routing_gain": metrics.total_routing_gain,
        "mean_harmonic_opportunity": metrics.mean_harmonic_opportunity,
        "max_link_utilisation": metrics.max_link_utilisation,
        "mean_decision_time_ms": metrics.mean_decision_time_ms,
        "mean_reduced_dimension": metrics.mean_reduced_dimension,
        "mean_full_dimension": metrics.mean_full_dimension,
        "capacity_violations": metrics.capacity_violations,
        "workflow_violations": metrics.workflow_violations,
        "intended_workflow_violations": int(sum(v > 2e-6 for v in intended)),
        "max_intended_workflow_residual": max(intended, default=0.0),
        "elapsed_s": elapsed,
        "config_hash": config_hash(),
        "release_hash": release_hash(root),
    }


def main():
    require_registered_environment("topology_controls.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="topology_control_results/topology_controls.csv")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    jobs = [
        (str(root), scale, beta, mode, method, seed)
        for scale, beta, mode in CONDITIONS
        for method in METHODS
        for seed in SEEDS
    ]
    rows = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, job): job for job in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            job = futs[fut]
            try:
                rows.append(fut.result())
            except Exception as exc:
                raise RuntimeError(f"failed job {job}") from exc
            if i % 10 == 0 or i == len(jobs):
                print(f"completed {i}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: (r["scale"], r["face_mode"], int(r["beta_1"]), r["method"], int(r["seed"])))
    with output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    meta = {
        "rows": len(rows),
        "jobs": len(jobs),
        "elapsed_s": perf_counter() - started,
        "config": config_payload(),
        "config_hash": config_hash(),
        "release_hash": release_hash(root),
    }
    (output.parent / "topology_control_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "rows": len(rows), "elapsed_s": meta["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()

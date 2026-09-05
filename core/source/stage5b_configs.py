"""Pre-registered Stage-5B confirmatory robustness configuration.

The HARMONIC-COOP v3 algorithm is unchanged. This stage uses untouched seeds
100--129 at both N30 and N60 and compares only the two feasibility-matched
methods: frozen HARMONIC-COOP and workflow-feasible particular flow.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np

from harmonic_coop import CellComplex, Plant, Task
from stage3_configs import (
    SCALES,
    HORIZON,
    DEADLINE_FACTOR,
    LINK_CAPACITY_SCALE,
    COMPUTE_LOAD_SCALE,
    DATA_VOLUME_SCALE,
    build_stage3_plant,
    engine_kwargs as _stage3_engine_kwargs,
)

SCENARIOS = (
    "irregular_unseen",
    "server_failure",
    "link_degradation",
    "workflow_shift",
)
METHODS = ("harmonic", "particular")
SEEDS_BY_SCALE = {"N30": tuple(range(100, 130)), "N60": tuple(range(100, 130))}
LOAD = 1.2
OVERLAP = "high"


FAILURE_NONINFERIORITY_MARGIN_ABS = 0.01
P95_CELL_WORSENING_TOL_REL = 0.02
NETWORK_CELL_GAIN_TARGET_REL = -0.03
MIN_P95_NONWORSE_CELLS = 8
MIN_NETWORK_GAIN_CELLS = 6
ALPHA = 0.05
FEASIBILITY_TOL = 2e-6


@dataclass(frozen=True)
class ScenarioMeta:
    failed_server: int = -1
    degraded_edges: tuple[int, ...] = ()
    topology_family: str = "grid"
    target_beta_1: int = -1


def engine_kwargs() -> dict:
    return dict(_stage3_engine_kwargs())


def _random_connected_graph(n: int, cycle_rank: int, seed: int) -> nx.Graph:
    rng = np.random.default_rng(seed)
    g = nx.Graph()
    g.add_nodes_from(range(n))
    order = list(rng.permutation(n))
    for i in range(1, n):
        g.add_edge(order[i], order[int(rng.integers(0, i))])
    target_edges = n - 1 + cycle_rank
    while g.number_of_edges() < target_edges:
        u, v = (int(x) for x in rng.choice(n, size=2, replace=False))
        g.add_edge(u, v)
    return g


def build_irregular_plant(scale: str, seed: int) -> tuple[Plant, list[int], ScenarioMeta]:
    spec = SCALES[scale]
    target_beta = spec.target_beta_1
    n_faces = 12 if scale == "N30" else 24
    cycle_rank = n_faces + target_beta
    g = _random_connected_graph(spec.n_nodes, cycle_rank, 50_000 + 97 * seed + spec.n_nodes)
    cycles = nx.cycle_basis(g)
    if len(cycles) != cycle_rank:
        raise RuntimeError(f"cycle basis rank mismatch: {len(cycles)} != {cycle_rank}")
    cycles = sorted((tuple(int(v) for v in c) for c in cycles), key=lambda c: (len(c), c))
    faces = cycles[:n_faces]
    edges = sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in g.edges())
    cx = CellComplex(n_nodes=spec.n_nodes, edges=edges, faces=faces)
    cx.check_chain_complex()

    rng = np.random.default_rng(51_000 + seed + 31 * spec.n_nodes)
    degree_order = [v for v, _d in sorted(g.degree, key=lambda x: (-x[1], x[0]))]
    pool = degree_order[: max(2 * spec.n_servers, spec.n_servers)]
    servers = sorted(int(x) for x in rng.choice(pool, spec.n_servers, replace=False))
    gateways = [i for i in range(spec.n_nodes) if i not in set(servers)]

    server_speed = np.full(spec.n_nodes, 0.45)
    server_speed[servers] = rng.uniform(1.0, 2.0, size=len(servers))
    server_capacity = np.full(spec.n_nodes, 100.0)
    server_capacity[servers] = rng.uniform(50.0, 80.0, size=len(servers))
    link_capacity = LINK_CAPACITY_SCALE * rng.uniform(3.4, 6.4, size=cx.n_edges)
    plant = Plant(
        cx=cx,
        server_speed=server_speed,
        server_capacity=server_capacity,
        link_capacity=link_capacity,
        workflows=list(faces),
        gateways=gateways,
        servers=servers,
    )
    hub = degree_order[0]
    hot = [i for i, f in enumerate(faces) if hub in f][:3]
    if not hot:
        hot = list(range(min(3, len(faces))))
    return plant, hot, ScenarioMeta(topology_family="irregular", target_beta_1=target_beta)


def _critical_edges(plant: Plant, fraction: float = 0.10) -> list[int]:
    g = nx.Graph()
    g.add_nodes_from(range(plant.n_nodes))
    for e, (u, v) in enumerate(plant.cx.edges):
        g.add_edge(u, v, edge_id=e)
    bc = nx.edge_betweenness_centrality(g, normalized=True)
    ranked = sorted(
        ((float(score), int(g[u][v]["edge_id"])) for (u, v), score in bc.items()),
        reverse=True,
    )
    n = max(1, int(round(fraction * plant.cx.n_edges)))
    return sorted(e for _score, e in ranked[:n])


def build_scenario_plant(scale: str, scenario: str, seed: int) -> tuple[Plant, list[int], ScenarioMeta]:
    if scenario == "irregular_unseen":
        return build_irregular_plant(scale, seed)

    plant, hot = build_stage3_plant(scale, seed)
    if scenario == "server_failure":
        failed = int(max(plant.servers, key=lambda s: (plant.server_speed[s], -s)))
        plant.servers = [s for s in plant.servers if s != failed]
        plant.server_speed[failed] = 0.45
        plant.server_capacity[failed] = 0.0
        return plant, hot, ScenarioMeta(
            failed_server=failed,
            topology_family="grid",
            target_beta_1=SCALES[scale].target_beta_1,
        )

    if scenario == "link_degradation":
        degraded = _critical_edges(plant)
        plant.link_capacity[degraded] *= 0.50
        return plant, hot, ScenarioMeta(
            degraded_edges=tuple(degraded),
            topology_family="grid",
            target_beta_1=SCALES[scale].target_beta_1,
        )

    if scenario == "workflow_shift":
        return plant, hot, ScenarioMeta(
            topology_family="grid",
            target_beta_1=SCALES[scale].target_beta_1,
        )

    raise ValueError(f"unknown scenario={scenario}")


def _workflow_probs(n_faces: int, hot: list[int], mass: float = 0.85) -> np.ndarray:
    p = np.full(n_faces, (1.0 - mass) / max(n_faces, 1))
    if hot:
        p[hot] += mass / len(hot)
    p /= p.sum()
    return p


def generate_robust_tasks(
    plant: Plant,
    hot: list[int],
    scale: str,
    scenario: str,
    seed: int,
) -> list[Task]:
    spec = SCALES[scale]
    rng = np.random.default_rng(60_000 + seed + 41 * spec.n_nodes)
    arrivals = np.sort(rng.uniform(0.0, HORIZON, size=spec.n_tasks))
    n_faces = len(plant.workflows)
    if n_faces == 0:
        raise RuntimeError("robustness scenario has no operational workflows")

    p_first = _workflow_probs(n_faces, hot)
    if scenario == "workflow_shift":
        hot_set = set(hot)
        candidates = [i for i in range(n_faces) if i not in hot_set]
        hot_second = candidates[-min(3, len(candidates)):] if candidates else hot
        p_second = _workflow_probs(n_faces, hot_second)
    else:
        p_second = p_first

    median_speed = float(np.median(plant.server_speed[plant.servers]))
    median_link = float(np.median(plant.link_capacity))
    server_set = set(plant.servers)
    tasks: list[Task] = []
    for k, arrival in enumerate(arrivals):
        probs = p_first if arrival < HORIZON / 2 else p_second
        wf = int(rng.choice(n_faces, p=probs))
        face = plant.workflows[wf]
        stages = len(face)
        stage_load = COMPUTE_LOAD_SCALE * LOAD * rng.uniform(0.8, 1.6, size=stages)
        data_size = DATA_VOLUME_SCALE * LOAD * rng.uniform(0.25, 0.8, size=stages)
        if scenario in {"irregular_unseen", "link_degradation"}:
            stage_load *= rng.lognormal(mean=0.0, sigma=0.08, size=stages)
            data_size *= rng.lognormal(mean=0.0, sigma=0.08, size=stages)
        origin = next((v for v in face if v not in server_set), plant.gateways[0])
        expected_compute = float(np.sum(stage_load)) / max(median_speed, 1e-9)
        expected_network = 2.8 * float(data_size[0]) / max(median_link, 1e-9)
        deadline = float(arrival + DEADLINE_FACTOR * (expected_compute + expected_network + 0.7))
        tasks.append(Task(
            task_id=k,
            workflow_id=wf,
            arrival=float(arrival),
            deadline=deadline,
            stage_load=np.asarray(stage_load, float),
            data_size=np.asarray(data_size, float),
            origin=int(origin),
        ))
    return tasks


def config_payload() -> dict:
    return {
        "stage": "5B-confirmatory",
        "scenarios": SCENARIOS,
        "methods": METHODS,
        "seeds_by_scale": SEEDS_BY_SCALE,
        "load": LOAD,
        "overlap": OVERLAP,
        "engine": engine_kwargs(),
        "gates": {
            "failure_noninferiority_margin_abs": FAILURE_NONINFERIORITY_MARGIN_ABS,
            "p95_cell_worsening_tol_rel": P95_CELL_WORSENING_TOL_REL,
            "network_cell_gain_target_rel": NETWORK_CELL_GAIN_TARGET_REL,
            "min_p95_nonworse_cells": MIN_P95_NONWORSE_CELLS,
            "min_network_gain_cells": MIN_NETWORK_GAIN_CELLS,
            "alpha": ALPHA,
            "feasibility_tol": FEASIBILITY_TOL,
        },
    }


def config_hash() -> str:
    raw = json.dumps(config_payload(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def algorithm_hash(root: str | Path | None = None) -> str:
    root = Path(root or Path(__file__).resolve().parent)
    h = hashlib.sha256()
    for p in sorted((root / "harmonic_coop").glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes())
    h.update((root / "stage3_configs.py").read_bytes())
    return h.hexdigest()[:16]


def release_hash(root: str | Path | None = None) -> str:
    root = Path(root or Path(__file__).resolve().parent)
    h = hashlib.sha256()
    for name in ["stage3_configs.py", "stage5b_configs.py", "stage5b_run.py", "stage5b_analyze.py"]:
        p = root / name
        h.update(name.encode()); h.update(p.read_bytes())
    h.update(algorithm_hash(root).encode())
    return h.hexdigest()[:16]

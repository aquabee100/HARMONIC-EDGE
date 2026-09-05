"""Corrected Stage-3 viability configuration for HARMONIC-COOP v3.

The v2 tranche accidentally disabled cooperative placement (candidate_pool=1,
max_coordinate_passes=0), used a very loose ten-second routing window, and
created compute-dominated workloads.  This configuration evaluates the fixed
algorithm in a communication-coupled IIoT workflow regime while retaining a
separate compute-bound control in the report.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from harmonic_coop import CellComplex, Plant, Task


@dataclass(frozen=True)
class ScaleSpec:
    name: str
    rows: int
    cols: int
    target_beta_1: int
    n_servers: int
    n_tasks: int

    @property
    def n_nodes(self) -> int:
        return self.rows * self.cols


SCALES: dict[str, ScaleSpec] = {
    "N30": ScaleSpec("N30", rows=5, cols=6, target_beta_1=5, n_servers=6, n_tasks=18),
    "N60": ScaleSpec("N60", rows=6, cols=10, target_beta_1=8, n_servers=10, n_tasks=18),
}
LOADS = (1.0, 1.2)
OVERLAPS = ("medium", "high")
METHODS = ("graph_shortest", "particular", "harmonic")
SEEDS = tuple(range(30))

BATCH_SIZE = 3
ROUTING_WINDOW = 1.5
CANDIDATE_POOL = 3
MAX_COORDINATE_PASSES = 1
HORIZON = 10.0
DEADLINE_FACTOR = 1.25
CONTROL_FRACTION = 0.15




LINK_CAPACITY_SCALE = 0.70
COMPUTE_LOAD_SCALE = 0.45
DATA_VOLUME_SCALE = 2.50


def _grid_edges_cells(rows: int, cols: int):
    def nid(r: int, c: int) -> int:
        return r * cols + c

    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append((nid(r, c), nid(r, c + 1)))
            if r + 1 < rows:
                edges.append((nid(r, c), nid(r + 1, c)))

    cells = [
        (nid(r, c), nid(r, c + 1), nid(r + 1, c + 1), nid(r + 1, c))
        for r in range(rows - 1)
        for c in range(cols - 1)
    ]
    coords = [(r, c) for r in range(rows - 1) for c in range(cols - 1)]
    return edges, cells, coords


def build_stage3_plant(scale: str, seed: int) -> tuple[Plant, list[int]]:
    spec = SCALES[scale]
    rng = np.random.default_rng(10_000 + seed + 101 * spec.n_nodes)
    edges, all_cells, coords = _grid_edges_cells(spec.rows, spec.cols)
    cycle_rank = len(all_cells)
    n_faces = cycle_rank - spec.target_beta_1
    if n_faces <= 0:
        raise ValueError("target beta_1 leaves no operational faces")

    hotspot_original = [
        i for i, (r, c) in enumerate(coords)
        if r < min(2, spec.rows - 1) and c < min(3, spec.cols - 1)
    ]
    chosen = hotspot_original[: min(len(hotspot_original), n_faces)]
    remaining = [i for i in range(len(all_cells)) if i not in chosen]
    if len(chosen) < n_faces:
        chosen.extend(
            int(i)
            for i in rng.choice(remaining, size=n_faces - len(chosen), replace=False)
        )
    chosen = sorted(chosen)
    faces = [all_cells[i] for i in chosen]
    hotspot_face_ids = [j for j, original in enumerate(chosen) if original in hotspot_original]

    n = spec.n_nodes
    eligible = np.arange(spec.cols, n)
    servers = sorted(int(x) for x in rng.choice(eligible, spec.n_servers, replace=False))
    gateways = [i for i in range(n) if i not in servers]

    cx = CellComplex(n_nodes=n, edges=edges, faces=faces)
    cx.check_chain_complex()

    server_speed = np.full(n, 0.45)
    server_speed[servers] = rng.uniform(1.0, 2.0, size=len(servers))
    server_capacity = np.full(n, 100.0)
    server_capacity[servers] = rng.uniform(50.0, 80.0, size=len(servers))
    link_capacity = LINK_CAPACITY_SCALE * rng.uniform(3.0, 6.0, size=cx.n_edges)

    plant = Plant(
        cx=cx,
        server_speed=server_speed,
        server_capacity=server_capacity,
        link_capacity=link_capacity,
        workflows=faces,
        gateways=gateways,
        servers=servers,
    )
    return plant, hotspot_face_ids


def generate_stage3_tasks(
    plant: Plant,
    hotspot_face_ids: list[int],
    scale: str,
    load: float,
    overlap: str,
    seed: int,
) -> list[Task]:
    spec = SCALES[scale]
    if overlap not in OVERLAPS:
        raise ValueError(f"unknown overlap={overlap}")
    rng = np.random.default_rng(20_000 + seed + int(100 * load) + 17 * spec.n_nodes)
    arrivals = np.sort(rng.uniform(0.0, HORIZON, size=spec.n_tasks))

    n_faces = len(plant.workflows)
    hot_mass = 0.55 if overlap == "medium" else 0.85
    probs = np.full(n_faces, (1.0 - hot_mass) / n_faces)
    if hotspot_face_ids:
        probs[hotspot_face_ids] += hot_mass / len(hotspot_face_ids)
    probs /= probs.sum()

    median_speed = float(np.median(plant.server_speed[plant.servers]))
    median_link = float(np.median(plant.link_capacity))
    server_set = set(plant.servers)
    tasks: list[Task] = []
    for k, arrival in enumerate(arrivals):
        wf = int(rng.choice(n_faces, p=probs))
        face = plant.workflows[wf]
        stages = len(face)
        stage_load = COMPUTE_LOAD_SCALE * load * rng.uniform(0.8, 1.6, size=stages)
        data_size = DATA_VOLUME_SCALE * load * rng.uniform(0.25, 0.8, size=stages)
        origin = next((v for v in face if v not in server_set), plant.gateways[0])

        expected_compute = float(np.sum(stage_load)) / max(median_speed, 1e-9)



        expected_network = 2.5 * float(data_size[0]) / max(median_link, 1e-9)
        deadline = float(
            arrival + DEADLINE_FACTOR * (expected_compute + expected_network + 0.6)
        )
        tasks.append(
            Task(
                task_id=k,
                workflow_id=wf,
                arrival=float(arrival),
                deadline=deadline,
                stage_load=stage_load,
                data_size=data_size,
                origin=int(origin),
            )
        )
    return tasks


def engine_kwargs() -> dict:
    return {
        "batch_size": BATCH_SIZE,
        "routing_window": ROUTING_WINDOW,
        "candidate_pool": CANDIDATE_POOL,
        "max_coordinate_passes": MAX_COORDINATE_PASSES,
        "deadline_penalty": 8.0,
        "weight_network": 0.25,
        "weight_energy": 0.02,
        "backlog_cost": 1.0,
        "congestion_weight": 1.0,
        "control_fraction": CONTROL_FRACTION,
    }


def config_payload() -> dict:
    return {
        "scales": {k: asdict(v) for k, v in SCALES.items()},
        "loads": LOADS,
        "overlaps": OVERLAPS,
        "methods": METHODS,
        "seeds": SEEDS,
        "engine": engine_kwargs(),
        "horizon": HORIZON,
        "deadline_factor": DEADLINE_FACTOR,
        "link_capacity_scale": LINK_CAPACITY_SCALE,
        "compute_load_scale": COMPUTE_LOAD_SCALE,
        "data_volume_scale": DATA_VOLUME_SCALE,
    }


def config_hash() -> str:
    raw = json.dumps(config_payload(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def release_hash(root: str | Path | None = None) -> str:
    root = Path(root or Path(__file__).resolve().parent)
    files = sorted((root / "harmonic_coop").glob("*.py"))
    files += [root / "stage3_configs.py", root / "stage3_run.py", root / "stage3_analyze.py"]
    h = hashlib.sha256()
    for path in files:
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]

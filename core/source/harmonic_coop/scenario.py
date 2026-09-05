"""
scenario.py
===========

Industrial-IoT plant scenario for cooperative task offloading.

A plant contains sensors/machines, gateways, heterogeneous edge servers,
controllers and actuators, connected by server-to-server links that allow
cooperative task forwarding. Workloads arrive as *multi-stage industrial
workflows*

        sensing -> preprocessing -> inference -> control -> feedback

whose stages may execute on different cooperating edge servers. A complete
operational workflow (with its feedback path closing the loop) is a physically
justified 2-cell (face) of the complex.

This module turns a high-level plant description into

  * a :class:`~harmonic_coop.cell_complex.CellComplex` (V, E, F),
  * per-server compute capacities/speeds,
  * a stream of :class:`Task` workflow instances,

which the offloading engine and simulator consume.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cell_complex import CellComplex, complex_from_graph





@dataclass
class Task:
    """One workflow instance to be offloaded."""

    task_id: int
    workflow_id: int
    arrival: float
    deadline: float
    stage_load: np.ndarray
    data_size: np.ndarray
    origin: int


@dataclass
class Plant:
    """Static description of the IIoT cell + dynamic task capability."""

    cx: CellComplex
    server_speed: np.ndarray
    server_capacity: np.ndarray
    link_capacity: np.ndarray
    workflows: list[tuple[int, ...]]
    gateways: list[int] = field(default_factory=list)
    servers: list[int] = field(default_factory=list)

    @property
    def n_nodes(self) -> int:
        return self.cx.n_nodes

    def stage_nodes(self, workflow_id: int) -> tuple[int, ...]:
        """The ordered node sequence (default placement) of a workflow."""
        return self.workflows[workflow_id]





def build_plant(
    n_servers: int = 8,
    n_gateways: int = 3,
    n_workflows: int = 4,
    workflow_len: int = 4,
    connectivity: float = 0.35,
    seed: int | None = 0,
) -> Plant:
    """Generate a random-but-reproducible IIoT plant.

    Nodes 0..n_gateways-1 are gateways; the rest are edge servers. Links are a
    connected random topology among all nodes. Workflows are closed loops that
    visit a gateway then a chain of servers and return (feedback), each forming
    one face.
    """
    rng = np.random.default_rng(seed)
    n_nodes = n_gateways + n_servers
    gateways = list(range(n_gateways))
    servers = list(range(n_gateways, n_nodes))



    perm = rng.permutation(n_nodes)
    edges: set[tuple[int, int]] = set()
    for k in range(1, n_nodes):
        a = int(perm[k])
        bnd = int(perm[rng.integers(0, k)])
        e = (min(a, bnd), max(a, bnd))
        edges.add(e)

    max_extra = int(connectivity * n_nodes * (n_nodes - 1) / 2)
    attempts = 0
    while len(edges) < (n_nodes - 1) + max_extra and attempts < 20 * max_extra + 50:
        i, j = rng.integers(0, n_nodes, size=2)
        attempts += 1
        if i == j:
            continue
        e = (int(min(i, j)), int(max(i, j)))
        edges.add(e)
    edge_list = sorted(edges)





    adj = {v: set() for v in range(n_nodes)}
    for (i, j) in edge_list:
        adj[i].add(j)
        adj[j].add(i)

    workflows: list[tuple[int, ...]] = []
    edge_set = set(edge_list)
    for _ in range(n_workflows):
        g = int(rng.choice(gateways))
        chain = [g]
        cur = g
        for _s in range(workflow_len - 1):

            cand = [s for s in servers if s not in chain]
            nxt = int(rng.choice(cand)) if cand else int(rng.choice(servers))
            chain.append(nxt)

            e = (min(cur, nxt), max(cur, nxt))
            if e not in edge_set:
                edge_set.add(e)
            cur = nxt

        e = (min(cur, g), max(cur, g))
        if e not in edge_set:
            edge_set.add(e)
        workflows.append(tuple(chain))

    edge_list = sorted(edge_set)


    cx = complex_from_graph(n_nodes, edge_list, workflows)


    server_speed = np.ones(n_nodes)
    server_speed[servers] = rng.uniform(1.0, 4.0, size=len(servers))
    server_speed[gateways] = rng.uniform(0.3, 0.8, size=len(gateways))
    server_capacity = rng.uniform(4.0, 12.0, size=n_nodes)
    link_capacity = rng.uniform(3.0, 9.0, size=cx.n_edges)

    return Plant(
        cx=cx,
        server_speed=server_speed,
        server_capacity=server_capacity,
        link_capacity=link_capacity,
        workflows=workflows,
        gateways=gateways,
        servers=servers,
    )





def generate_task_stream(
    plant: Plant,
    n_tasks: int = 200,
    horizon: float = 100.0,
    load_scale: float = 1.0,
    deadline_slack: float = 6.0,
    seed: int | None = 1,
) -> list[Task]:
    """Poisson-ish arrival stream of workflow tasks."""
    rng = np.random.default_rng(seed)
    n_wf = len(plant.workflows)
    arrivals = np.sort(rng.uniform(0.0, horizon, size=n_tasks))
    tasks: list[Task] = []
    for k in range(n_tasks):
        wf = int(rng.integers(0, n_wf))
        stages = len(plant.workflows[wf])
        stage_load = load_scale * rng.uniform(0.5, 2.0, size=stages)
        data_size = rng.uniform(0.3, 1.5, size=stages)
        origin = plant.workflows[wf][0]
        deadline = arrivals[k] + deadline_slack * (1.0 + 0.3 * rng.standard_normal())
        tasks.append(
            Task(
                task_id=k,
                workflow_id=wf,
                arrival=float(arrivals[k]),
                deadline=float(deadline),
                stage_load=stage_load,
                data_size=data_size,
                origin=origin,
            )
        )
    return tasks

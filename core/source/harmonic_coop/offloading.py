"""
offloading.py
=============

Joint cooperative task-allocation using harmonic-optimal routing cost.

For each arriving task the engine

  1. generates feasible cooperative server allocations (which server runs each
     workflow stage),
  2. for a candidate allocation ``a`` computes the induced server workload
     balance ``b(a)`` and the workflow circulation requirement ``c(a)``,
  3. builds a feasible particular flow ``x_p(a)``,
  4. solves the beta_1-dimensional harmonic routing subproblem to get the
     *optimally corrected* network cost,
  5. scores the candidate by the marginal objective

         dJ(u,a) = D_compute(u,a) + D_network(x*(a)) + E(u,a),

  6. commits the allocation with the smallest marginal objective.

The harmonic basis and the constraint operators depend only on the topology,
so they are computed once and reused across all task decisions (the online
cost is dominated by the tiny beta_1-dimensional solves).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cell_complex import CellComplex
from .cost_model import QuadraticCost
from .harmonic_solver import (
    solve_quadratic_closed_form,
    solve_quadratic_capacity,
)
from .hodge import HarmonicSpace, harmonic_basis
from .feasible_flow import particular_flow
from .scenario import Plant, Task





@dataclass
class Allocation:
    """Placement of workflow stages on servers + the routing it induces."""

    stage_servers: tuple[int, ...]
    b: np.ndarray
    c: np.ndarray
    compute_delay: float
    energy: float


@dataclass
class Decision:
    task_id: int
    allocation: Allocation
    x: np.ndarray
    network_cost: float
    marginal_objective: float
    beta_1: int
    solve_dimension: int
    network_delay: float
    estimated_latency: float
    met_deadline: bool





@dataclass
class OffloadingEngine:
    plant: Plant
    cost: QuadraticCost
    weight_compute: float = 1.0
    weight_network: float = 1.0
    weight_energy: float = 0.3
    latency_congestion: float = 0.15
    n_candidates: int = 6
    use_capacity: bool = False
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))


    _harmonic: HarmonicSpace = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._harmonic = harmonic_basis(self.plant.cx)




    def _candidate_allocations(self, task: Task) -> list[Allocation]:
        """Generate cooperative placements of the task's stages onto servers."""
        cx = self.plant.cx
        plant = self.plant
        stages = len(task.stage_load)
        default = plant.workflows[task.workflow_id]

        candidates: list[tuple[int, ...]] = [tuple(default)]

        pool = plant.servers
        for _ in range(self.n_candidates - 1):
            placement = [default[0]]
            for _s in range(1, stages):
                placement.append(int(self.rng.choice(pool)))
            candidates.append(tuple(placement))

        allocs: list[Allocation] = []
        for placement in candidates:
            allocs.append(self._build_allocation(task, placement))
        return allocs

    def _build_allocation(self, task: Task, placement: tuple[int, ...]) -> Allocation:
        cx = self.plant.cx
        plant = self.plant
        stages = len(task.stage_load)


        compute_delay = 0.0
        energy = 0.0
        for s in range(stages):
            node = placement[s]
            speed = plant.server_speed[node]
            compute_delay += task.stage_load[s] / max(speed, 1e-6)
            energy += 0.1 * task.stage_load[s]






        b = np.zeros(cx.n_nodes)
        route_nodes = list(placement) + [placement[0]]
        for s in range(stages):
            src = route_nodes[s]
            dst = route_nodes[s + 1]
            vol = task.data_size[s]
            if src != dst:
                b[src] -= vol
                b[dst] += vol
                energy += 0.05 * vol
        b -= b.mean()


        c = np.zeros(cx.n_faces) if cx.n_faces else np.zeros(0)
        if cx.n_faces:


            wf = task.workflow_id
            if wf < cx.n_faces:
                c[wf] = float(np.mean(task.data_size))

        return Allocation(
            stage_servers=placement,
            b=b,
            c=c,
            compute_delay=compute_delay,
            energy=energy,
        )




    def _network_cost(self, alloc: Allocation) -> tuple[np.ndarray, float]:
        cx = self.plant.cx
        H = self._harmonic.H
        x_p = particular_flow(cx, alloc.b, alloc.c if cx.n_faces else None)

        if self.use_capacity:
            alpha = solve_quadratic_capacity(
                H, x_p, self.cost.Q, self.cost.d, self.plant.link_capacity
            )
            x = x_p + (H @ alpha if H.shape[1] else 0.0)
        else:
            _, x, _ = solve_quadratic_closed_form(H, x_p, self.cost.Q, self.cost.d)

        return x, self.cost.value(x)




    def decide(self, task: Task) -> Decision:
        best: Decision | None = None
        for alloc in self._candidate_allocations(task):
            x, net_cost = self._network_cost(alloc)
            marginal = (
                self.weight_compute * alloc.compute_delay
                + self.weight_network * net_cost
                + self.weight_energy * alloc.energy
            )




            network_delay = self.latency_congestion * net_cost
            est_latency = alloc.compute_delay + network_delay
            met = (task.arrival + est_latency) <= task.deadline
            dec = Decision(
                task_id=task.task_id,
                allocation=alloc,
                x=x,
                network_cost=net_cost,
                marginal_objective=float(marginal),
                beta_1=self._harmonic.beta_1,
                solve_dimension=self._harmonic.beta_1,
                network_delay=float(network_delay),
                estimated_latency=float(est_latency),
                met_deadline=bool(met),
            )
            if best is None or dec.marginal_objective < best.marginal_objective:
                best = dec
        assert best is not None
        return best

    def run(self, tasks: list[Task]) -> list[Decision]:
        return [self.decide(t) for t in tasks]





@dataclass
class FullSpaceEngine(OffloadingEngine):
    """Same allocator, but network cost from full-space convex optimisation.

    Used to confirm the harmonic engine matches the full-space engine while
    being far cheaper.
    """

    def _network_cost(self, alloc: Allocation):
        from .baselines import full_space_kkt

        cx = self.plant.cx
        sol = full_space_kkt(cx, alloc.b, self.cost.Q, self.cost.d,
                             c=alloc.c if cx.n_faces else None)
        return sol.x, sol.cost


@dataclass
class ParticularOnlyEngine(OffloadingEngine):
    """Ablation: no harmonic correction at all (uses x_p only).

    This is the topology-blind control -- it shows what the harmonic degrees of
    freedom actually buy.
    """

    def _network_cost(self, alloc: Allocation):
        cx = self.plant.cx
        x_p = particular_flow(cx, alloc.b, alloc.c if cx.n_faces else None)
        return x_p, self.cost.value(x_p)

"""R4-A8 published-baseline mechanism adaptations.

These are deterministic, whole-task adaptations of eight *published* method
families in the common HARMONIC-COOP simulator.  They are not claimed as
bit-for-bit reproductions of the authors' original wireless/partial/DAG/auction
systems.  The companion fidelity registry states every retained and replaced
component.
"""
from __future__ import annotations

from typing import Literal, Sequence
import numpy as np

from .cell_complex import CellComplex
from .dynamic_offloading import DynamicHarmonicOffloadingEngine
from .hodge import harmonic_basis
from .multicommodity import (
    CommodityDemand,
    MultiCommodityCost,
    MultiCommoditySolution,
    solve_multicommodity_harmonic,
    solve_multicommodity_shortest_path,
)
from .scenario import Task

PublishedModeR4A8 = Literal[
    "comg_chen2016",
    "data_msga_sahni2019",
    "mdag_sahni2021",
    "mhmt_pco_sahni2021",
    "auction_dto_liu2023",
    "tors_li2025",
    "cec_zhang2022",
    "spbp_zhao2025",
]

PUBLISHED_METHODS_R4A8: tuple[PublishedModeR4A8, ...] = (
    "comg_chen2016",
    "data_msga_sahni2019",
    "mdag_sahni2021",
    "mhmt_pco_sahni2021",
    "auction_dto_liu2023",
    "tors_li2025",
    "cec_zhang2022",
    "spbp_zhao2025",
)


def _strip_workflow_constraints(commodities: Sequence[CommodityDemand]) -> list[CommodityDemand]:
    return [CommodityDemand(b=np.asarray(c.b, float).copy(), c=None, name=c.name) for c in commodities]


class PublishedBaselinePolicyMixin:
    """Policy mixin usable with synthetic, Alibaba, and bounded SWaT engines."""

    def __init__(
        self,
        *args,
        published_mode: PublishedModeR4A8,
        queue_weight: float = 1.0,
        path_weight: float = 1.0,
        scarcity_weight: float = 0.25,
        adaptation_coordinate_passes: int | None = None,
        **kwargs,
    ) -> None:
        self.published_mode = published_mode
        self.queue_weight = float(queue_weight)
        self.path_weight = float(path_weight)
        self.scarcity_weight = float(scarcity_weight)




        if adaptation_coordinate_passes is None:
            adaptation_coordinate_passes = 0
        kwargs["max_coordinate_passes"] = max(int(adaptation_coordinate_passes), 0)
        kwargs["pairwise_refinement"] = False
        kwargs["candidate_pool"] = None
        super().__init__(*args, **kwargs)

    def __post_init__(self) -> None:
        super().__post_init__()
        self._graph_cx = CellComplex(
            n_nodes=self.plant.cx.n_nodes,
            edges=list(self.plant.cx.edges),
            faces=[],
        )
        self._graph_harmonic = harmonic_basis(self._graph_cx)


    def _queue_feasible_servers(self, task: Task, decision_time: float, temp: np.ndarray | None = None) -> list[int]:
        avail = self._server_available if temp is None else temp
        load = self._task_compute(task)
        out = []
        for s in self.plant.servers:
            backlog_work = max(float(avail[s]) - decision_time, 0.0) * float(self.plant.server_speed[s])
            if backlog_work + load <= float(self.plant.server_capacity[s]) + 1e-9:
                out.append(int(s))
        return out or [int(max(self.plant.servers, key=lambda s: self.plant.server_speed[s]))]

    def _path_delay_proxy(self, task: Task, server: int) -> float:
        return float(self._base_distance[task.origin, server] * self._task_volume(task))

    def _finish_proxy(self, task: Task, server: int, decision_time: float, temp: np.ndarray) -> float:
        net = self._path_delay_proxy(task, server)
        start = max(float(task.arrival) + net, float(temp[server]), decision_time)
        return start + self._task_compute(task) / max(float(self.plant.server_speed[server]), 1e-9)

    def _workflow_priority_order(self, tasks: Sequence[Task]) -> list[int]:



        idx = list(range(len(tasks)))
        return sorted(
            idx,
            key=lambda i: (
                float(tasks[i].deadline - tasks[i].arrival),
                -float(np.sum(tasks[i].stage_load)),
                int(tasks[i].workflow_id),
                int(tasks[i].task_id),
            ),
        )


    def _initial_placement(self, tasks: Sequence[Task], decision_time: float) -> tuple[int, ...]:
        mode = self.published_mode
        temp = self._server_available.copy()
        placement = [-1] * len(tasks)

        order = self._workflow_priority_order(tasks) if mode in {
            "mdag_sahni2021", "mhmt_pco_sahni2021", "auction_dto_liu2023"
        } else list(range(len(tasks)))



        if mode == "comg_chen2016":
            for i in order:
                task = tasks[i]
                servers = self._queue_feasible_servers(task, decision_time, temp)
                s = min(servers, key=lambda x: (self._finish_proxy(task, x, decision_time, temp), x))
                placement[i] = s
                temp[s] = self._finish_proxy(task, s, decision_time, temp)
            for _ in range(3):
                changed = False
                counts = {s: placement.count(s) for s in self.plant.servers}
                for i, task in enumerate(tasks):
                    old = placement[i]
                    best = old
                    best_cost = np.inf
                    for s in self._queue_feasible_servers(task, decision_time):
                        congestion = (counts.get(s, 0) - (1 if s == old else 0) + 1) / max(float(self.plant.server_speed[s]), 1e-9)
                        cost = self._path_delay_proxy(task, s) + self.queue_weight * max(self._server_available[s] - decision_time, 0.0) + congestion * self._task_compute(task)
                        if (cost, s) < (best_cost, best):
                            best_cost, best = float(cost), int(s)
                    if best != old:
                        placement[i] = best
                        changed = True
                if not changed:
                    break
            return tuple(int(x) for x in placement)

        for i in order:
            task = tasks[i]
            servers = self._queue_feasible_servers(task, decision_time, temp)
            if mode == "data_msga_sahni2019":



                def score(s: int) -> float:
                    path = self._path_delay_proxy(task, s)
                    util = float(np.mean(np.maximum(self._link_available - decision_time, 0.0)))
                    return self._finish_proxy(task, s, decision_time, temp) + 0.5 * path * util
            elif mode == "mdag_sahni2021":

                score = lambda s: self._finish_proxy(task, s, decision_time, temp)
            elif mode == "mhmt_pco_sahni2021":


                score = lambda s: (
                    self._path_delay_proxy(task, s)
                    + max(temp[s] - decision_time, 0.0)
                    + self._task_compute(task) / max(float(self.plant.server_speed[s]), 1e-9)
                    + 0.2 * self._path_delay_proxy(task, s) ** 2
                )
            elif mode == "auction_dto_liu2023":


                def score(s: int) -> float:
                    backlog = max(temp[s] - decision_time, 0.0)
                    remaining = max(float(self.plant.server_capacity[s]) - backlog * float(self.plant.server_speed[s]), 1e-9)
                    scarcity = self._task_compute(task) / remaining
                    return self._finish_proxy(task, s, decision_time, temp) + self.scarcity_weight * scarcity
            elif mode == "tors_li2025":



                score = lambda s: (
                    self.path_weight * self._path_delay_proxy(task, s)
                    + self.queue_weight * max(temp[s] - decision_time, 0.0)
                    + self._task_compute(task) / max(float(self.plant.server_speed[s]), 1e-9)
                )
            elif mode == "spbp_zhao2025":
                mean_cap = float(np.mean(self.plant.link_capacity))
                max_cap = float(np.max(self.plant.link_capacity))
                score = lambda s: (
                    self.path_weight * self._base_distance[task.origin, s] * mean_cap * max_cap * self._task_volume(task)
                    + self.queue_weight * max(temp[s] - decision_time, 0.0)
                    + self._task_compute(task) / max(float(self.plant.server_speed[s]), 1e-9)
                )
            else:
                score = lambda s: self._finish_proxy(task, s, decision_time, temp)
            s = min(servers, key=lambda x: (float(score(x)), int(x)))
            placement[i] = int(s)
            temp[s] = self._finish_proxy(task, s, decision_time, temp)
        return tuple(int(x) for x in placement)


    def _weighted_path_cost(self, cost: MultiCommodityCost, mode: str) -> MultiCommodityCost:
        cap = np.maximum(np.asarray(self.plant.link_capacity, float), 1e-9)
        d = np.asarray(cost.d, float).copy()
        if mode == "spbp_zhao2025":
            d = self.queue_weight * d + self.path_weight * (float(np.mean(cap)) * float(np.max(cap))) / cap
        elif mode == "tors_li2025":


            d = d + self.path_weight / cap
        return MultiCommodityCost(
            q=np.asarray(cost.q, float).copy(),
            d=d,
            smooth_eps=cost.smooth_eps,
            commodity_ridge=cost.commodity_ridge,
            commodity_linear=cost.commodity_linear,
        )

    def _solve_routing(
        self,
        commodities: Sequence[CommodityDemand],
        cost: MultiCommodityCost,
        warm_alpha: np.ndarray | None = None,
        solver_tol: float | None = None,
        mode_override=None,
    ) -> MultiCommoditySolution:
        cap = self._batch_capacity()
        graph_commodities = _strip_workflow_constraints(commodities)
        tol = float(self.final_solver_tol if solver_tol is None else solver_tol)
        mode = self.published_mode

        if mode in {"data_msga_sahni2019", "mhmt_pco_sahni2021", "cec_zhang2022"}:

            return solve_multicommodity_harmonic(
                self._graph_cx,
                graph_commodities,
                cost,
                cap,
                harmonic=self._graph_harmonic,
                tol=tol,
                max_iter=500,
            )
        path_cost = self._weighted_path_cost(cost, mode)
        return solve_multicommodity_shortest_path(
            self._graph_cx,
            graph_commodities,
            path_cost,
            cap,
            beta_1_value=self._graph_harmonic.beta_1,
        )


class PublishedBaselineEngineR4A8(PublishedBaselinePolicyMixin, DynamicHarmonicOffloadingEngine):
    pass

class WorkflowConstrainedPublishedEngineR4A8(PublishedBaselinePolicyMixin, DynamicHarmonicOffloadingEngine):
    """Published placement mechanism with the common workflow-feasible response.

    This control preserves each published-family placement/priority mechanism,
    but replaces its native graph routing with the identical registered
    conservation, face-signature, capacity, and harmonic routing response used
    in the common feasible problem.  It is explicitly a constrained adaptation,
    not a reproduction of the source paper.
    """
    def _solve_routing(self, commodities, cost, warm_alpha=None, solver_tol=None, mode_override=None):
        return DynamicHarmonicOffloadingEngine._solve_routing(
            self, commodities, cost, warm_alpha=warm_alpha,
            solver_tol=solver_tol, mode_override=mode_override,
        )

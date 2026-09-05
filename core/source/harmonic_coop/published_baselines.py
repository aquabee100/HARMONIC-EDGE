"""Matched published-method adaptations for HARMONIC-COOP Stage 4A.

The implementations in this module are deliberately explicit about scope.
They reproduce the *decision mechanism* of two published method families in
our frozen whole-task, fluid-capacity IIoT simulator; they are not presented as
bit-for-bit reproductions of the authors' original wireless simulators.

Methods
-------
``nearest_edge``
    Nearest-server cooperative offloading with residual-capacity shortest-path
    routing. A common benchmark in MEC/offloading studies.

``delay_greedy``
    One-step delay-aware placement using current link and compute backlogs,
    followed by residual-capacity shortest-path routing.

``spbp_adapted``
    Whole-task matched adaptation of shortest-path-biased Backpressure (SP-BP)
    joint offloading/routing. Physical-link bias is inverse long-term rate;
    virtual compute-link bias is inverse service rate; current link/server
    backlogs enter the one-step biased metric.

``cec_ca_matched``
    Whole-task, negligible-result-flow special case of congestion-aware
    collaborative edge-computing routing/offloading. It optimises the same
    convex communication objective over the graph-only multi-commodity
    feasible set. The original published family does not include the proposed
    operational B2 workflow constraints, so those residuals are reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np

from .cell_complex import CellComplex
from .dynamic_offloading import DynamicHarmonicOffloadingEngine
from .hodge import HarmonicSpace, harmonic_basis
from .multicommodity import (
    CommodityDemand,
    MultiCommodityCost,
    MultiCommoditySolution,
    solve_multicommodity_harmonic,
    solve_multicommodity_shortest_path,
    solve_multicommodity_full_reference,
    solve_multicommodity_generic_nullspace,
    solve_multicommodity_workflow_repair,
    solve_multicommodity_workflow_repair_nullspace,
)
from .scenario import Plant, Task

PublishedMode = Literal[
    "nearest_edge",
    "delay_greedy",
    "spbp_adapted",
    "cec_ca_matched",
    "cec_workflow_fullspace",
    "cec_workflow_nullspace",
    "cec_workflow_repair",
]


def _strip_workflow_constraints(
    commodities: Sequence[CommodityDemand],
) -> list[CommodityDemand]:
    return [CommodityDemand(b=np.asarray(c.b, float).copy(), c=None, name=c.name) for c in commodities]


@dataclass
class PublishedBaselineEngine(DynamicHarmonicOffloadingEngine):
    """Run one matched published-method adaptation in the frozen simulator."""

    published_mode: PublishedMode = "delay_greedy"
    spbp_queue_weight: float = 1.0
    spbp_bias_weight: float = 1.0

    _graph_cx: CellComplex = field(init=False, repr=False)
    _graph_harmonic: HarmonicSpace = field(init=False, repr=False)

    def __post_init__(self) -> None:


        super().__post_init__()
        self._graph_cx = CellComplex(
            n_nodes=self.plant.cx.n_nodes,
            edges=list(self.plant.cx.edges),
            faces=[],
        )
        self._graph_harmonic = harmonic_basis(self._graph_cx)


        if self.published_mode in {
            "nearest_edge", "delay_greedy", "spbp_adapted",
            "cec_workflow_fullspace", "cec_workflow_nullspace", "cec_workflow_repair",
        }:
            self.max_coordinate_passes = 0




    def _nearest_feasible_server(self, task: Task, decision_time: float) -> int:
        load = self._task_compute(task)
        scored: list[tuple[float, int]] = []
        for s in self.plant.servers:
            backlog_work = max(self._server_available[s] - decision_time, 0.0) * self.plant.server_speed[s]
            if backlog_work + load > self.plant.server_capacity[s] + 1e-9:
                continue
            scored.append((float(self._base_distance[task.origin, s]), int(s)))
        if not scored:
            return int(max(self.plant.servers, key=lambda s: self.plant.server_speed[s]))
        return min(scored)[1]

    def _delay_greedy_server(self, task: Task, decision_time: float) -> int:
        load = self._task_compute(task)
        volume = self._task_volume(task)
        scored: list[tuple[float, int]] = []
        for s in self.plant.servers:
            backlog_work = max(self._server_available[s] - decision_time, 0.0) * self.plant.server_speed[s]
            if backlog_work + load > self.plant.server_capacity[s] + 1e-9:
                continue
            net = self._base_distance[task.origin, s] * volume
            queue = max(self._server_available[s] - decision_time, 0.0)
            comp = load / max(self.plant.server_speed[s], 1e-9)
            scored.append((float(net + queue + comp), int(s)))
        if not scored:
            return int(max(self.plant.servers, key=lambda s: self.plant.server_speed[s]))
        return min(scored)[1]

    def _spbp_server(self, task: Task, decision_time: float) -> int:
        """One-step extended-graph SP-BP placement adaptation.

        The paper's virtual compute link is represented by inverse server
        service rate plus its real-time compute backlog. Physical path bias is
        inverse long-term link rate; current physical queues are represented by
        persistent link backlog along the path through the common base-distance
        metric and a source-side average backlog correction.
        """
        load = self._task_compute(task)
        volume = self._task_volume(task)
        mean_cap = float(np.mean(self.plant.link_capacity))
        max_cap = float(np.max(self.plant.link_capacity))
        bias_scale = mean_cap * max_cap
        physical_backlog = np.maximum(self._link_available - decision_time, 0.0)
        mean_backlog = float(np.mean(physical_backlog))

        scored: list[tuple[float, int]] = []
        for s in self.plant.servers:
            backlog_work = max(self._server_available[s] - decision_time, 0.0) * self.plant.server_speed[s]
            if backlog_work + load > self.plant.server_capacity[s] + 1e-9:
                continue

            path_bias = self._base_distance[task.origin, s] * bias_scale * volume

            virtual_bias = load / max(self.plant.server_speed[s], 1e-9)
            compute_queue = max(self._server_available[s] - decision_time, 0.0)
            score = (
                self.spbp_bias_weight * (path_bias + virtual_bias)
                + self.spbp_queue_weight * (mean_backlog + compute_queue)
            )
            scored.append((float(score), int(s)))
        if not scored:
            return int(max(self.plant.servers, key=lambda s: self.plant.server_speed[s]))
        return min(scored)[1]

    def _initial_placement(self, tasks: Sequence[Task], decision_time: float) -> tuple[int, ...]:


        original = self._server_available.copy()
        temp = original.copy()
        placement: list[int] = []
        try:
            for task in tasks:
                self._server_available = temp
                if self.published_mode == "nearest_edge":
                    s = self._nearest_feasible_server(task, decision_time)
                elif self.published_mode == "spbp_adapted":
                    s = self._spbp_server(task, decision_time)
                else:
                    s = self._delay_greedy_server(task, decision_time)
                placement.append(int(s))
                temp[s] = max(temp[s], decision_time, task.arrival) + self._task_compute(task) / max(
                    self.plant.server_speed[s], 1e-9
                )
        finally:
            self._server_available = original
        return tuple(placement)




    def _spbp_cost(self, cost: MultiCommodityCost) -> MultiCommodityCost:
        cap = np.maximum(np.asarray(self.plant.link_capacity, float), 1e-9)
        mean_cap = float(np.mean(cap))
        max_cap = float(np.max(cap))
        shortest_path_bias = (mean_cap * max_cap) / cap

        d = self.spbp_queue_weight * np.asarray(cost.d, float) + self.spbp_bias_weight * shortest_path_bias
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
        active_tol = float(self.final_solver_tol if solver_tol is None else solver_tol)

        if self.published_mode in {"nearest_edge", "delay_greedy"}:
            return solve_multicommodity_shortest_path(
                self._graph_cx,
                graph_commodities,
                cost,
                cap,
                beta_1_value=self._graph_harmonic.beta_1,
            )

        if self.published_mode == "spbp_adapted":
            return solve_multicommodity_shortest_path(
                self._graph_cx,
                graph_commodities,
                self._spbp_cost(cost),
                cap,
                beta_1_value=self._graph_harmonic.beta_1,
            )

        if self.published_mode == "cec_ca_matched":





            return solve_multicommodity_harmonic(
                self._graph_cx,
                graph_commodities,
                cost,
                cap,
                harmonic=self._graph_harmonic,
                tol=active_tol,
                max_iter=500,
            )

        if self.published_mode == "cec_workflow_fullspace":




            return solve_multicommodity_full_reference(
                self.plant.cx, commodities, cost, cap,
                tol=max(active_tol, 1e-6), max_iter=500,
            )

        if self.published_mode == "cec_workflow_nullspace":





            return solve_multicommodity_generic_nullspace(
                self.plant.cx, commodities, cost, cap,
                tol=active_tol, max_iter=500,
            )

        if self.published_mode == "cec_workflow_repair":



            graph_solution = solve_multicommodity_harmonic(
                self._graph_cx, graph_commodities, cost, cap,
                harmonic=self._graph_harmonic,
                tol=active_tol, max_iter=500,
            )
            if not graph_solution.success:
                return graph_solution
            return solve_multicommodity_workflow_repair_nullspace(
                self.plant.cx, commodities, cost, cap, graph_solution.X,
                secondary_cost_weight=0.0, tol=active_tol, max_iter=300,
            )

        raise ValueError(f"unknown published_mode={self.published_mode}")

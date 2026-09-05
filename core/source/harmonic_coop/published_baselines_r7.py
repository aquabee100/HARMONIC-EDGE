"""R7 expanded literature-baseline adaptations.

This module extends the R4-A8 published-method adaptation set with four
classical heterogeneous-computing mapping heuristics from Braun et al. (JPDC,
2001): MET, MCT, Min-Min, and Max-Min.

The same disclosure rule as R4-A8 applies: these are deterministic whole-task
adaptations in the common HARMONIC-COOP simulator, not bit-for-bit
reproductions of the original systems.  Classical methods contribute only the
server-mapping mechanism; native routing uses the common graph-only shortest-
path layer, while the registered-feasible control replaces routing with the
same node-face harmonic response used for every placement policy.
"""
from __future__ import annotations

from typing import Literal, Sequence
import numpy as np

from .published_baselines_r4a8 import (
    PublishedBaselinePolicyMixin as _R4A8Mixin,
    PublishedModeR4A8,
    PUBLISHED_METHODS_R4A8,
)
from .dynamic_offloading import DynamicHarmonicOffloadingEngine
from .multicommodity import (
    CommodityDemand,
    MultiCommodityCost,
    MultiCommoditySolution,
    solve_multicommodity_shortest_path,
)
from .scenario import Task

ClassicalModeR7 = Literal[
    "met_braun2001",
    "mct_braun2001",
    "minmin_braun2001",
    "maxmin_braun2001",
]

PublishedModeR7 = Literal[
    "comg_chen2016",
    "data_msga_sahni2019",
    "mdag_sahni2021",
    "mhmt_pco_sahni2021",
    "auction_dto_liu2023",
    "tors_li2025",
    "cec_zhang2022",
    "spbp_zhao2025",
    "met_braun2001",
    "mct_braun2001",
    "minmin_braun2001",
    "maxmin_braun2001",
]

CLASSICAL_METHODS_R7: tuple[ClassicalModeR7, ...] = (
    "met_braun2001",
    "mct_braun2001",
    "minmin_braun2001",
    "maxmin_braun2001",
)

PUBLISHED_METHODS_R7: tuple[str, ...] = tuple(PUBLISHED_METHODS_R4A8) + CLASSICAL_METHODS_R7



DISTINCT_MAIN_METHODS_R7: tuple[str, ...] = (
    "met_braun2001",
    "mct_braun2001",
    "minmin_braun2001",
    "maxmin_braun2001",
    "comg_chen2016",
    "data_msga_sahni2019",
    "mdag_sahni2021",
    "mhmt_pco_sahni2021",
    "tors_li2025",
    "spbp_zhao2025",
)


def _strip_workflow_constraints(commodities: Sequence[CommodityDemand]) -> list[CommodityDemand]:
    return [CommodityDemand(b=np.asarray(c.b, float).copy(), c=None, name=c.name) for c in commodities]


class PublishedBaselinePolicyMixinR7(_R4A8Mixin):
    """R4-A8 mechanisms plus four classical whole-task mapping controls."""

    def __init__(self, *args, published_mode: PublishedModeR7, **kwargs) -> None:
        self._r7_mode = str(published_mode)



        super().__init__(*args, published_mode=published_mode, **kwargs)

    def _classical_exec_time(self, task: Task, server: int) -> float:
        return self._task_compute(task) / max(float(self.plant.server_speed[server]), 1e-9)

    def _classical_completion_time(
        self, task: Task, server: int, decision_time: float, temp: np.ndarray
    ) -> float:
        """Edge-computing adaptation of expected completion time.

        Braun et al. define completion time as machine availability plus ETC.
        Here a whole-task offload also incurs a deterministic path-transfer
        proxy, so the communication term is added before compute completion.
        """
        transfer = self._path_delay_proxy(task, server)
        ready = max(float(task.arrival) + transfer, float(temp[server]), decision_time)
        return ready + self._classical_exec_time(task, server)

    def _initial_placement(self, tasks: Sequence[Task], decision_time: float) -> tuple[int, ...]:
        mode = self._r7_mode
        if mode not in CLASSICAL_METHODS_R7:
            return super()._initial_placement(tasks, decision_time)

        n = len(tasks)
        placement = [-1] * n
        temp = self._server_available.copy()

        if mode == "met_braun2001":


            for i, task in enumerate(tasks):
                servers = self._queue_feasible_servers(task, decision_time, temp)
                s = min(
                    servers,
                    key=lambda j: (self._classical_exec_time(task, int(j)), int(j)),
                )
                placement[i] = int(s)


                temp[s] = self._classical_completion_time(task, int(s), decision_time, temp)
            return tuple(int(x) for x in placement)

        if mode == "mct_braun2001":


            for i, task in enumerate(tasks):
                servers = self._queue_feasible_servers(task, decision_time, temp)
                s = min(
                    servers,
                    key=lambda j: (
                        self._classical_completion_time(task, int(j), decision_time, temp),
                        int(j),
                    ),
                )
                placement[i] = int(s)
                temp[s] = self._classical_completion_time(task, int(s), decision_time, temp)
            return tuple(int(x) for x in placement)




        unmapped = set(range(n))
        while unmapped:
            candidates: list[tuple[float, int, int]] = []
            for i in sorted(unmapped):
                task = tasks[i]
                servers = self._queue_feasible_servers(task, decision_time, temp)
                best_s = min(
                    servers,
                    key=lambda j: (
                        self._classical_completion_time(task, int(j), decision_time, temp),
                        int(j),
                    ),
                )
                best_ct = self._classical_completion_time(task, int(best_s), decision_time, temp)
                candidates.append((float(best_ct), int(i), int(best_s)))

            if mode == "minmin_braun2001":
                _, i, s = min(candidates, key=lambda z: (z[0], z[1], z[2]))
            else:


                max_ct = max(z[0] for z in candidates)
                tied = [z for z in candidates if abs(z[0] - max_ct) <= 1e-12]
                _, i, s = min(tied, key=lambda z: (z[1], z[2]))

            placement[i] = int(s)
            temp[s] = self._classical_completion_time(tasks[i], int(s), decision_time, temp)
            unmapped.remove(i)

        return tuple(int(x) for x in placement)

    def _solve_routing(
        self,
        commodities: Sequence[CommodityDemand],
        cost: MultiCommodityCost,
        warm_alpha: np.ndarray | None = None,
        solver_tol: float | None = None,
        mode_override=None,
    ) -> MultiCommoditySolution:
        if self._r7_mode not in CLASSICAL_METHODS_R7:
            return super()._solve_routing(
                commodities, cost, warm_alpha=warm_alpha,
                solver_tol=solver_tol, mode_override=mode_override,
            )




        cap = self._batch_capacity()
        graph_commodities = _strip_workflow_constraints(commodities)
        return solve_multicommodity_shortest_path(
            self._graph_cx,
            graph_commodities,
            cost,
            cap,
            beta_1_value=self._graph_harmonic.beta_1,
        )


class PublishedBaselineEngineR7(PublishedBaselinePolicyMixinR7, DynamicHarmonicOffloadingEngine):
    pass


class WorkflowConstrainedPublishedEngineR7(PublishedBaselinePolicyMixinR7, DynamicHarmonicOffloadingEngine):
    """Expanded placement adaptation with the common registered response."""

    def _solve_routing(self, commodities, cost, warm_alpha=None, solver_tol=None, mode_override=None):
        return DynamicHarmonicOffloadingEngine._solve_routing(
            self, commodities, cost, warm_alpha=warm_alpha,
            solver_tol=solver_tol, mode_override=mode_override,
        )

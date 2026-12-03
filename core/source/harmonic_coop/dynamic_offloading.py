"""Dynamic cooperative task offloading with persistent compute/link contention.

The v1 prototype evaluated tasks independently.  This corrected engine makes
three resource effects persistent across decisions:

* per-link reservation calendars,
* per-server compute calendars and queue-capacity checks,
* multi-task shared-capacity routing inside each decision batch.

The proposed deterministic algorithm alternates between server placement and
Betti-reduced multi-commodity harmonic routing.  Each accepted coordinate move
must decrease the same predicted batch objective, so the placement loop is
monotone.  A matched `particular` mode removes only the harmonic optimisation
while retaining the same operational workflow faces, candidate set, calendars,
and objective.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import itertools
from time import perf_counter
from typing import Literal, Sequence

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .hodge import HarmonicSpace, harmonic_basis
from .feasible_flow import ParticularFlowOperator, stacked_constraint
from .multicommodity import (
    CommodityDemand,
    MultiCommodityCost,
    MultiCommoditySolution,
    commodity_from_source_sink,
    equality_violation,
    particular_flows,
    shared_physical_load,
    solve_multicommodity_full_reference,
    solve_multicommodity_harmonic,
    solve_multicommodity_harmonic_feasibility_projection,
    solve_multicommodity_shortest_path,
)
from .scenario import Plant, Task


SolverMode = Literal["harmonic", "particular", "feasibility_projection", "full_oracle", "graph_shortest"]
SearchPolicy = Literal["coordinate_pairwise", "exhaustive_screen", "certified_best_first"]
TimelineMode = Literal["execution_only", "wall_clock"]


from .routing_fallback import conic_routing_check
from .certified_numerics import (
    verified_assignment_bound,
    verified_capacity_infeasible,
)


class InfeasibleBatchError(RuntimeError):
    """Raised when no placement can satisfy the registered batch constraints."""




def _structural_bridge_edges(B1: np.ndarray) -> np.ndarray:
    """Return exact bridge-edge indices of the one-skeleton.

    Every circulation satisfying ``B1 x = 0`` is identically zero on a graph
    bridge.  Hence a bridge is harmonic-invariant independently of the
    floating-point null-space basis.  The edge-indexed Tarjan traversal keeps
    parallel edges distinct, so parallel channels are never falsely marked as
    bridges.
    """
    incidence = np.asarray(B1)
    if incidence.ndim != 2:
        raise ValueError("B1 must be a two-dimensional incidence matrix")
    n_vertices, n_edges = incidence.shape
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(n_vertices)]
    for edge in range(n_edges):
        ends = np.flatnonzero(np.abs(incidence[:, edge]) > 0)
        if ends.size != 2:

            continue
        u, v = int(ends[0]), int(ends[1])
        if u == v:
            continue
        adjacency[u].append((v, edge))
        adjacency[v].append((u, edge))

    discovery = np.full(n_vertices, -1, dtype=int)
    low = np.full(n_vertices, -1, dtype=int)
    bridges: list[int] = []
    clock = 0

    def dfs(u: int, parent_edge: int) -> None:
        nonlocal clock
        discovery[u] = low[u] = clock
        clock += 1
        for v, edge in adjacency[u]:
            if edge == parent_edge:
                continue
            if discovery[v] < 0:
                dfs(v, edge)
                low[u] = min(low[u], low[v])
                if low[v] > discovery[u]:
                    bridges.append(edge)
            else:
                low[u] = min(low[u], discovery[v])

    for root in range(n_vertices):
        if discovery[root] < 0:
            dfs(root, -1)
    return np.asarray(sorted(set(bridges)), dtype=int)


@dataclass
class DynamicDecision:
    task_id: int
    workflow_id: int
    source: int
    server: int
    arrival: float
    network_finish: float
    network_delay: float
    compute_start: float
    compute_wait: float
    completion: float
    latency: float
    deadline: float
    met_deadline: bool
    data_volume: float
    compute_load: float
    commodity_flow: np.ndarray
    workflow_violation: float
    decision_overhead_s: float = 0.0
    execution_network_delay: float = 0.0
    wall_network_delay: float = 0.0
    execution_completion: float = 0.0
    wall_completion: float = 0.0
    execution_latency: float = 0.0
    wall_latency: float = 0.0
    met_deadline_execution: bool = True
    met_deadline_wall: bool = True


@dataclass
class BatchDecision:
    batch_id: int
    task_ids: tuple[int, ...]
    placement: tuple[int, ...]
    solver_mode: str
    objective: float
    routing_objective: float
    routing_gain: float
    harmonic_opportunity: float
    beta_1: int
    reduced_dimension: int
    full_dimension: int
    capacity_violation: float
    equality_violation: float
    coordinate_iterations: int
    decision_time_s: float
    monotone_trace: tuple[float, ...]
    decisions: tuple[DynamicDecision, ...]
    timeline_mode: str = "execution_only"
    decision_start_time: float = 0.0
    decision_ready_time: float = 0.0
    routing_solve_time_s: float = 0.0
    nonrouting_decision_time_s: float = 0.0
    n_routing_solves: int = 0
    realised_objective: float = 0.0
    applied_decision_overhead_s: float = 0.0
    pairwise_iterations: int = 0
    screen_shortlist_size: int = 0
    split_depth: int = 0
    original_batch_size: int = 0
    invariant_pruned_candidates: int = 0
    certified_lower_bound: float = np.nan
    certified_upper_bound: float = np.nan
    certified_relative_gap: float = np.nan
    certified_optimal: bool = False
    certified_timed_out: bool = False
    certified_expanded_nodes: int = 0
    certified_generated_nodes: int = 0
    certified_complete_evaluations: int = 0
    certified_pruned_by_bound: int = 0
    certified_pruned_by_queue: int = 0
    certified_pruned_by_invariant: int = 0
    certified_pruned_by_capacity_lp: int = 0
    certified_max_open_nodes: int = 0


@dataclass
class DynamicRunMetrics:
    n_tasks: int
    n_batches: int
    deadline_miss_rate: float
    p50_latency: float
    p95_latency: float
    p99_latency: float
    mean_latency: float
    mean_network_delay: float
    p95_network_delay: float
    mean_compute_wait: float
    total_routing_objective: float
    total_routing_gain: float
    mean_harmonic_opportunity: float
    max_link_utilisation: float
    mean_decision_time_ms: float
    beta_1: int
    mean_reduced_dimension: float
    mean_full_dimension: float
    capacity_violations: int
    workflow_violations: int
    execution_deadline_miss_rate: float = 0.0
    execution_p95_latency: float = 0.0
    execution_mean_latency: float = 0.0
    wall_deadline_miss_rate: float = 0.0
    wall_p95_latency: float = 0.0
    wall_mean_latency: float = 0.0
    mean_routing_solve_time_ms: float = 0.0
    mean_nonrouting_decision_time_ms: float = 0.0
    mean_decision_overhead_per_task_ms: float = 0.0


@dataclass
class _Evaluation:
    placement: tuple[int, ...]
    objective: float
    routing: MultiCommoditySolution
    network_finish: np.ndarray
    network_delay: np.ndarray
    compute_start: np.ndarray
    compute_wait: np.ndarray
    completion: np.ndarray
    latency: np.ndarray
    routing_gain: float
    harmonic_opportunity: float
    feasible: bool


@dataclass(frozen=True)
class _CertifiedPairCache:
    """Cached task--server data for certified placement search."""

    candidate_lists: tuple[tuple[int, ...], ...]
    g: np.ndarray
    q: np.ndarray
    dual_g: np.ndarray
    dual_q: np.ndarray
    quadratic_independent: np.ndarray
    ridge_independent: np.ndarray
    equality_rhs: np.ndarray
    dual_matrix_shared: np.ndarray
    dual_matrix_latency: np.ndarray
    volumes: np.ndarray
    route_energy_lb: np.ndarray
    network_ready_lb: np.ndarray
    service_time: np.ndarray
    arrivals: np.ndarray
    deadlines: np.ndarray
    routing_q: np.ndarray
    routing_d: np.ndarray
    backlog: np.ndarray
    decision_time: float
    origins: np.ndarray
    cut_sides: tuple[np.ndarray, ...]
    cut_edges: tuple[np.ndarray, ...]
    Xp: np.ndarray
    invariant_load: np.ndarray
    task_work: np.ndarray
    existing_work: np.ndarray
    invariant_edges: np.ndarray
    tangent_route_lb: np.ndarray
    tangent_route_constant: np.ndarray
    tangent_network_lb: np.ndarray
    tangent_network_constant: np.ndarray


@dataclass
class _CertifiedSearchResult:
    placement: tuple[int, ...]
    evaluation: _Evaluation
    lower_bound: float
    upper_bound: float
    relative_gap: float
    optimal: bool
    timed_out: bool
    expanded_nodes: int
    generated_nodes: int
    complete_evaluations: int
    pruned_by_bound: int
    pruned_by_queue: int
    pruned_by_invariant: int
    pruned_by_capacity_lp: int
    max_open_nodes: int
    search_trace: tuple[float, ...]
    unresolved_placements: int = 0


class UnresolvedBatchError(InfeasibleBatchError):
    pass


@dataclass
class DynamicHarmonicOffloadingEngine:
    """Deterministic joint placement + multi-commodity harmonic flow engine."""

    plant: Plant
    solver_mode: SolverMode = "harmonic"
    batch_size: int = 3
    control_fraction: float = 0.15
    routing_window: float = 1.0
    candidate_pool: int | None = None
    max_coordinate_passes: int = 3
    pairwise_refinement: bool = False
    max_pairwise_passes: int = 2
    deadline_penalty: float = 8.0
    weight_network: float = 0.25
    weight_energy: float = 0.02
    tail_latency_weight: float = 0.0
    backlog_cost: float = 0.5
    congestion_weight: float = 1.0
    service_time_weight: float = 1.0
    urgency_min_slack: float = 0.25
    urgency_max: float = 8.0
    smooth_eps: float = 1e-5
    search_solver_tol: float = 1e-3
    final_solver_tol: float = 2e-5
    timeline_mode: TimelineMode = "execution_only"
    decision_overhead_override_s: float | None = None
    particular_screened_placement: bool = False
    feasibility_corrected_screening: bool = False
    search_policy: SearchPolicy = "coordinate_pairwise"
    max_exhaustive_placements: int = 5000
    harmonic_shortlist_size: int = 1
    adaptive_shortlist_relative_gap: float | None = None
    adaptive_shortlist_min_size: int = 1
    shortlist_solver_tol: float = 1e-4
    accelerated_exhaustive_screen: bool = False
    invariant_edge_tol: float = 1e-10
    split_infeasible_batches: bool = False
    certified_time_budget_s: float | None = None
    certified_bound_safety: float = 1e-9


    certified_boxed_dual_extra_safety: float = 0.0
    certified_use_queue_lp: bool = True
    certified_use_invariant_certificate: bool = True
    certified_use_capacity_lp: bool = True
    certified_bound_model: str = "harmonic"
    certified_branching_rule: str = "regret"
    certified_use_greedy_warm_start: bool = True
    certified_use_coupled_dual: bool = False
    certified_coupled_sign_patterns: int = 8
    certified_coupled_dual_iterations: int = 3
    certified_use_screen_warm_start: bool = True
    certified_use_assignment_lp_bound: bool = True
    certified_use_calendar_bound: bool = True
    certified_tangent_response_count: int = 3
    certified_dual_maxiter: int = 5
    certified_solver_fallback: bool = True
    certified_use_calendar_landscape: bool = True
    certified_calendar_landscape_limit: int = 50000
    certified_screen_warm_start_size: int = 3
    certified_screen_warm_start_limit: int = 2000
    rng_seed: int = 0
    precomputed_harmonic: HarmonicSpace | None = field(default=None, repr=False)

    _harmonic: HarmonicSpace = field(init=False, repr=False)
    _particular_operator: ParticularFlowOperator = field(init=False, repr=False)
    _link_available: np.ndarray = field(init=False, repr=False)
    _server_available: np.ndarray = field(init=False, repr=False)
    _base_distance: np.ndarray = field(init=False, repr=False)
    _batch_counter: int = field(default=0, init=False, repr=False)
    _last_invariant_pruned: int = field(default=0, init=False, repr=False)
    _total_invariant_pruned: int = field(default=0, init=False, repr=False)
    _split_event_count: int = field(default=0, init=False, repr=False)
    _max_split_depth: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._fallback_log: list[str] = []
        if float(self.certified_boxed_dual_extra_safety) < 0.0:
            raise ValueError(
                "certified_boxed_dual_extra_safety must be non-negative: a "
                "negative value would RAISE the reported lower bound"
            )
        if float(self.certified_bound_safety) < 0.0:
            raise ValueError("certified_bound_safety must be non-negative")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.routing_window <= 0:
            raise ValueError("routing_window must be positive")
        if self.max_coordinate_passes < 0 or self.max_pairwise_passes < 0:
            raise ValueError("placement pass limits must be non-negative")
        if self.search_policy not in ("coordinate_pairwise", "exhaustive_screen", "certified_best_first"):
            raise ValueError("unsupported search_policy")
        if self.max_exhaustive_placements <= 0:
            raise ValueError("max_exhaustive_placements must be positive")
        if self.harmonic_shortlist_size <= 0:
            raise ValueError("harmonic_shortlist_size must be positive")
        if self.adaptive_shortlist_min_size <= 0 or self.adaptive_shortlist_min_size > self.harmonic_shortlist_size:
            raise ValueError("adaptive shortlist minimum must be in [1, harmonic_shortlist_size]")
        if self.adaptive_shortlist_relative_gap is not None and self.adaptive_shortlist_relative_gap < 0:
            raise ValueError("adaptive shortlist relative gap must be non-negative")
        if self.shortlist_solver_tol <= 0:
            raise ValueError("shortlist_solver_tol must be positive")
        if self.timeline_mode not in ("execution_only", "wall_clock"):
            raise ValueError("timeline_mode must be execution_only or wall_clock")
        if not (0 < self.search_solver_tol and 0 < self.final_solver_tol):
            raise ValueError("solver tolerances must be positive")
        if self.decision_overhead_override_s is not None and self.decision_overhead_override_s < 0:
            raise ValueError("decision_overhead_override_s must be non-negative")
        if self.invariant_edge_tol < 0:
            raise ValueError("invariant_edge_tol must be non-negative")
        if self.tail_latency_weight < 0:
            raise ValueError("tail_latency_weight must be non-negative")
        if self.certified_time_budget_s is not None and self.certified_time_budget_s <= 0:
            raise ValueError("certified_time_budget_s must be positive when provided")
        if self.certified_bound_safety < 0:
            raise ValueError("certified_bound_safety must be non-negative")
        if self.certified_bound_model not in {"harmonic", "graph", "zero"}:
            raise ValueError("certified_bound_model must be harmonic, graph, or zero")
        if self.certified_branching_rule not in {"regret", "fixed"}:
            raise ValueError("certified_branching_rule must be regret or fixed")
        if self.certified_coupled_sign_patterns < 1:
            raise ValueError("certified_coupled_sign_patterns must be positive")
        if self.certified_coupled_dual_iterations < 1:
            raise ValueError("certified_coupled_dual_iterations must be positive")
        if self.certified_dual_maxiter < 0:
            raise ValueError("certified_dual_maxiter must be non-negative")
        if self.certified_calendar_landscape_limit < 0:
            raise ValueError("certified_calendar_landscape_limit must be non-negative")
        if self.certified_screen_warm_start_size < 0:
            raise ValueError("certified_screen_warm_start_size must be non-negative")
        if self.certified_screen_warm_start_limit < 0:
            raise ValueError("certified_screen_warm_start_limit must be non-negative")
        self._harmonic = (
            self.precomputed_harmonic
            if self.precomputed_harmonic is not None
            else harmonic_basis(self.plant.cx)
        )
        self._particular_operator = ParticularFlowOperator.from_complex(self.plant.cx)
        self._link_available = np.zeros(self.plant.cx.n_edges)
        self._server_available = np.zeros(self.plant.n_nodes)
        self._base_distance = self._all_pairs_link_delay()




    _certified_decisive_family: list = field(default_factory=list, repr=False)
    _certified_prune_provenance: list = field(default_factory=list, repr=False)
    _certified_dual_gaps: list = field(default_factory=list, repr=False)
    _certified_dual_rounding: list = field(default_factory=list, repr=False)
    _certified_capacity_certificates: list = field(default_factory=list, repr=False)

    def reset(self) -> None:
        self._link_available[:] = 0.0
        self._server_available[:] = 0.0
        self._batch_counter = 0
        self._last_invariant_pruned = 0
        self._total_invariant_pruned = 0
        self._split_event_count = 0
        self._max_split_depth = 0


        self._certified_decisive_family.clear()
        self._certified_prune_provenance.clear()
        self._certified_dual_gaps.clear()
        self._certified_dual_rounding.clear()
        self._certified_capacity_certificates.clear()

    def certificate_diagnostics(self) -> dict:
        """Aggregate the recorded certificate diagnostics (Table XI).

        Returns the observed maxima and means of the proved rounding
        correction and the primal--dual gap, together with capacity-certificate
        counts by status and the smallest strictly positive elastic dual value
        that was actually used to prune.
        """
        gaps = [float(g) for g in self._certified_dual_gaps if g is not None]
        rounds = [float(r) for r in self._certified_dual_rounding if r is not None]
        statuses: dict[str, int] = {}
        pruning_values: list[float] = []
        for status, value, _err in self._certified_capacity_certificates:
            statuses[status] = statuses.get(status, 0) + 1
            if status == "verified" and value > 0.0:
                pruning_values.append(float(value))
        attain: dict[str, int] = {}
        tiesets: dict[str, int] = {}
        verified_attaining = 0
        for names, verified, _lb in self._certified_decisive_family:
            for n in names:
                attain[n] = attain.get(n, 0) + 1
            key = "+".join(names) if names else "none"
            tiesets[key] = tiesets.get(key, 0) + 1
            verified_attaining += bool(verified)
        total = len(self._certified_decisive_family)

        prunes: dict[str, int] = {}
        prune_verified = 0
        for names, verified in self._certified_prune_provenance:
            key = "+".join(sorted(names)) if names else "none"
            prunes[key] = prunes.get(key, 0) + 1
            prune_verified += bool(verified)
        n_prunes = len(self._certified_prune_provenance)
        return {
            "bound_evaluations": total,
            "attainment_nonexclusive": attain,
            "attainment_tiesets_exclusive": tiesets,
            "attainment_verified_fraction": (verified_attaining / total) if total else None,
            "bound_prunes": n_prunes,
            "prune_provenance_exclusive": prunes,
            "prune_verified_fraction": (prune_verified / n_prunes) if n_prunes else None,
            "provenance_note": (
                "attainment counts are NONEXCLUSIVE (families may tie) and cover "
                "all bound evaluations; prune_* counts cover only candidates "
                "actually removed by a bound comparison"
            ),
            "assignment_certificates": len(self._certified_dual_gaps),
            "max_rounding_correction": max(rounds) if rounds else 0.0,
            "mean_rounding_correction": (sum(rounds) / len(rounds)) if rounds else 0.0,
            "max_primal_dual_gap": max(gaps) if gaps else 0.0,
            "mean_primal_dual_gap": (sum(gaps) / len(gaps)) if gaps else 0.0,
            "capacity_certificates_by_status": statuses,
            "min_positive_elastic_dual": min(pruning_values) if pruning_values else None,
            "capacity_prunes": len(pruning_values),
        }

    @property
    def beta_1(self) -> int:
        return self._harmonic.beta_1

    @property
    def link_available(self) -> np.ndarray:
        return self._link_available.copy()

    @property
    def server_available(self) -> np.ndarray:
        return self._server_available.copy()

    @property
    def total_invariant_pruned(self) -> int:
        return int(self._total_invariant_pruned)

    @property
    def split_event_count(self) -> int:
        return int(self._split_event_count)

    @property
    def max_split_depth(self) -> int:
        return int(self._max_split_depth)

    def _all_pairs_link_delay(self) -> np.ndarray:
        n = self.plant.n_nodes
        A = np.full((n, n), np.inf)
        np.fill_diagonal(A, 0.0)
        for e, (i, j) in enumerate(self.plant.cx.edges):
            w = 1.0 / max(float(self.plant.link_capacity[e]), 1e-9)
            A[i, j] = min(A[i, j], w)
            A[j, i] = min(A[j, i], w)
        return dijkstra(csr_matrix(A), directed=False)




    @staticmethod
    def _task_volume(task: Task) -> float:



        return float(max(np.asarray(task.data_size, float)[0], 1e-6))

    @staticmethod
    def _task_compute(task: Task) -> float:
        return float(np.sum(np.asarray(task.stage_load, float)))

    def _commodities(
        self,
        tasks: Sequence[Task],
        placement: Sequence[int],
    ) -> list[CommodityDemand]:
        out: list[CommodityDemand] = []
        for task, server in zip(tasks, placement):
            vol = self._task_volume(task)
            face = task.workflow_id if task.workflow_id < self.plant.cx.n_faces else None
            out.append(
                commodity_from_source_sink(
                    self.plant.cx,
                    source=task.origin,
                    sink=int(server),
                    volume=vol,
                    workflow_face=face,
                    workflow_magnitude=self.control_fraction * vol,
                    name=f"task-{task.task_id}",
                )
            )
        return out




    def _routing_cost(
        self,
        decision_time: float,
        tasks: Sequence[Task],
        placement: Sequence[int],
    ) -> MultiCommodityCost:
        """Convex system-travel-time objective aligned with realised delay.

        Let ``l_e=sum_k |x_ke|`` and let the fluid edge sojourn time be

            tau_e(l_e) = backlog_e + l_e / C_e.

        The total data-weighted communication delay is

            sum_e l_e * tau_e(l_e)
            = sum_e backlog_e*l_e + l_e^2/C_e.

        This is represented exactly by ``0.5*q*l^2+d*l`` with
        ``q=2/C`` and ``d=backlog``.  A small energy term is added to ``d``.
        Unlike the v2 surrogate, every reduction in the routing objective now
        reduces the same aggregate communication-delay quantity realised by
        the simulator.
        """
        del tasks, placement
        cap = np.maximum(np.asarray(self.plant.link_capacity, float), 1e-9)
        backlog = np.maximum(self._link_available - decision_time, 0.0)
        q = 2.0 * self.congestion_weight / cap
        d = self.backlog_cost * backlog + 0.02 / cap
        return MultiCommodityCost(q=q, d=d, smooth_eps=self.smooth_eps)

    def _batch_capacity(self) -> np.ndarray:
        return np.asarray(self.plant.link_capacity, float) * self.routing_window

    def _server_queue_feasible(
        self,
        tasks: Sequence[Task],
        placement: Sequence[int],
        decision_time: float,
    ) -> bool:
        assigned = np.zeros(self.plant.n_nodes)
        for task, server in zip(tasks, placement):
            assigned[int(server)] += self._task_compute(task)
        existing = np.maximum(self._server_available - decision_time, 0.0) * self.plant.server_speed
        return bool(np.all(existing + assigned <= self.plant.server_capacity + 1e-9))




    def _candidate_servers(self, task: Task, decision_time: float) -> list[int]:
        scores = []
        load = self._task_compute(task)
        for server in self.plant.servers:
            link = self._base_distance[task.origin, server] * self._task_volume(task)
            queue = max(self._server_available[server] - decision_time, 0.0)
            comp = load / max(self.plant.server_speed[server], 1e-9)
            scores.append((link + queue + comp, int(server)))
        scores.sort()
        if self.candidate_pool is None:
            return [s for _v, s in scores]
        return [s for _v, s in scores[: max(1, int(self.candidate_pool))]]

    def _initial_placement(self, tasks: Sequence[Task], decision_time: float) -> tuple[int, ...]:
        placement = []
        temp_avail = self._server_available.copy()
        for task in tasks:
            best_server = None
            best_score = np.inf
            load = self._task_compute(task)
            for server in self._candidate_servers(task, decision_time):
                backlog_work = max(temp_avail[server] - decision_time, 0.0) * self.plant.server_speed[server]
                if backlog_work + load > self.plant.server_capacity[server] + 1e-9:
                    continue
                net = self._base_distance[task.origin, server] * self._task_volume(task)
                start = max(task.arrival + net, temp_avail[server])
                finish = start + load / max(self.plant.server_speed[server], 1e-9)
                if finish < best_score:
                    best_score = finish
                    best_server = server
            if best_server is None:

                best_server = int(max(self.plant.servers, key=lambda s: self.plant.server_speed[s]))
            placement.append(best_server)
            temp_avail[best_server] = max(temp_avail[best_server], decision_time) + load / max(
                self.plant.server_speed[best_server], 1e-9
            )
        return tuple(placement)




    def _solve_routing(
        self,
        commodities: Sequence[CommodityDemand],
        cost: MultiCommodityCost,
        warm_alpha: np.ndarray | None = None,
        solver_tol: float | None = None,
        mode_override: SolverMode | None = None,
    ) -> MultiCommoditySolution:
        cap = self._batch_capacity()
        active_mode = self.solver_mode if mode_override is None else mode_override





        if active_mode == "harmonic" and self.beta_1 == 0:
            active_mode = "particular"
        bs = np.vstack([np.asarray(com.b, float) for com in commodities])
        if self.plant.cx.n_faces:
            cs = np.vstack([
                np.zeros(self.plant.cx.n_faces) if com.c is None else np.asarray(com.c, float)
                for com in commodities
            ])
        else:
            cs = None
        Xp = self._particular_operator.solve_many(bs, cs)

        if active_mode == "feasibility_projection":
            return solve_multicommodity_harmonic_feasibility_projection(
                self.plant.cx,
                commodities,
                cost,
                cap,
                harmonic=self._harmonic,
                X_p=Xp,
                alpha0=warm_alpha,
                tol=float(self.search_solver_tol if solver_tol is None else solver_tol),
            )
        if active_mode == "harmonic":
            return solve_multicommodity_harmonic(
                self.plant.cx,
                commodities,
                cost,
                cap,
                harmonic=self._harmonic,
                X_p=Xp,
                alpha0=warm_alpha,
                tol=float(self.final_solver_tol if solver_tol is None else solver_tol),
            )
        if active_mode == "full_oracle":
            return solve_multicommodity_full_reference(
                self.plant.cx,
                commodities,
                cost,
                cap,
                X0=Xp,
            )
        if active_mode == "graph_shortest":
            return solve_multicommodity_shortest_path(
                self.plant.cx, commodities, cost, cap, beta_1_value=self.beta_1
            )
        if active_mode == "particular":
            load = cost.load(Xp)
            cap_v = float(np.max(np.maximum(load - cap, 0.0)))

            return MultiCommoditySolution(
                X=Xp,
                X_p=Xp,
                alpha=np.zeros((len(commodities), self.beta_1)),
                load=load,
                objective=cost.value(Xp),
                success=cap_v <= 2e-6,
                status="particular_flow",
                method="particular_only",
                beta_1=self.beta_1,
                n_commodities=len(commodities),
                n_edges=self.plant.cx.n_edges,
                capacity_violation=cap_v,
                equality_violation=0.0,
                solve_time_s=0.0,
                iterations=0,
            )
        raise ValueError(f"unknown solver_mode={active_mode}")




    def _evaluate(
        self,
        tasks: Sequence[Task],
        placement: tuple[int, ...],
        decision_time: float,
        warm_alpha: np.ndarray | None = None,
        solver_tol: float | None = None,
        mode_override: SolverMode | None = None,
        routing_override: MultiCommoditySolution | None = None,
    ) -> _Evaluation:
        K = len(tasks)
        self._eval_context = (tuple(tasks), float(decision_time))
        if not self._server_queue_feasible(tasks, placement, decision_time):
            dummy = MultiCommoditySolution(
                X=np.zeros((K, self.plant.cx.n_edges)),
                X_p=np.zeros((K, self.plant.cx.n_edges)),
                alpha=np.zeros((K, self.beta_1)), load=np.zeros(self.plant.cx.n_edges),
                objective=np.inf, success=False, status="server_queue_infeasible",
                method=self.solver_mode, beta_1=self.beta_1, n_commodities=K,
                n_edges=self.plant.cx.n_edges, capacity_violation=np.inf,
                equality_violation=np.inf, solve_time_s=0.0, iterations=0,
            )
            z = np.full(K, np.inf)
            return _Evaluation(placement, np.inf, dummy, z, z, z, z, z, z, 0.0, 0.0, False)

        commodities = self._commodities(tasks, placement)
        cost = self._routing_cost(decision_time, tasks, placement)
        if routing_override is not None:
            routing = routing_override
        else:
            routing = self._solve_routing(commodities, cost, warm_alpha=warm_alpha, solver_tol=solver_tol, mode_override=mode_override)
        if not routing.success:
            z = np.full(K, np.inf)
            return _Evaluation(placement, np.inf, routing, z, z, z, z, z, z, 0.0, 0.0, False)





        cap = np.maximum(np.asarray(self.plant.link_capacity, float), 1e-9)
        backlog = np.maximum(self._link_available - decision_time, 0.0)
        edge_batch_service = routing.load / cap
        edge_sojourn = backlog + edge_batch_service
        volumes = np.asarray([self._task_volume(t) for t in tasks], float)
        hop_amount = np.abs(routing.X) / np.maximum(volumes[:, None], 1e-9)
        network_delay = np.sum(hop_amount * edge_sojourn[None, :], axis=1)
        network_finish = np.maximum(
            np.asarray([t.arrival for t in tasks], float), decision_time
        ) + network_delay


        temp_server = self._server_available.copy()
        compute_start = np.zeros(K)
        compute_wait = np.zeros(K)
        completion = np.zeros(K)
        for k, (task, server) in enumerate(zip(tasks, placement)):
            server = int(server)
            compute_start[k] = max(network_finish[k], temp_server[server], task.arrival)
            compute_wait[k] = max(compute_start[k] - network_finish[k], 0.0)
            duration = self._task_compute(task) / max(self.plant.server_speed[server], 1e-9)
            completion[k] = compute_start[k] + duration
            temp_server[server] = completion[k]

        latency = completion - np.asarray([t.arrival for t in tasks])
        deadlines = np.asarray([t.deadline for t in tasks])
        tardiness = np.maximum(completion - deadlines, 0.0)
        energy = float(np.sum(routing.load))
        objective = float(
            np.sum(latency)
            + self.tail_latency_weight * float(np.max(latency))
            + self.deadline_penalty * np.sum(tardiness)
            + self.weight_network * routing.objective
            + self.weight_energy * energy
        )
        routing_gain = max(float(cost.value(routing.X_p) - routing.objective), 0.0)
        if self.beta_1:
            projected = cost.gradient_x(routing.X_p) @ self._harmonic.H
            harmonic_opportunity = float(np.linalg.norm(projected))
        else:
            harmonic_opportunity = 0.0
        return _Evaluation(
            placement=placement,
            objective=objective,
            routing=routing,
            network_finish=network_finish,
            network_delay=network_delay,
            compute_start=compute_start,
            compute_wait=compute_wait,
            completion=completion,
            latency=latency,
            routing_gain=routing_gain,
            harmonic_opportunity=harmonic_opportunity,
            feasible=True,
        )

    def _accelerated_exhaustive_candidates(
        self,
        tasks: Sequence[Task],
        decision_time: float,
        evaluate,
        search_mode: SolverMode | None,
    ) -> list[tuple[float, tuple[int, ...], np.ndarray | None]]:
        """Vectorize the complete particular-flow screen without changing it.

        The legacy R5-A2 implementation called ``_evaluate`` once for every
        server assignment. This routine caches every task/server particular
        flow and evaluates queue feasibility, smooth shared load, routing cost,
        network delay, server serialization, and the complete screening score
        over the full placement product with NumPy. Capacity-infeasible
        particular flows still invoke the unchanged harmonic feasibility
        projection, so this is an implementation acceleration rather than a new
        decision rule.
        """
        candidate_lists = [self._candidate_servers(task, decision_time) for task in tasks]
        placements = np.asarray(list(itertools.product(*candidate_lists)), dtype=int)
        if placements.ndim != 2:
            placements = placements.reshape(-1, len(tasks))
        P, K = placements.shape
        if P > self.max_exhaustive_placements:
            raise RuntimeError(
                f"exhaustive screen requires {P} placements, above "
                f"max_exhaustive_placements={self.max_exhaustive_placements}"
            )

        existing = np.maximum(self._server_available - decision_time, 0.0) * self.plant.server_speed
        assigned = np.zeros((P, self.plant.n_nodes), dtype=float)
        row = np.arange(P)
        task_compute = np.asarray([self._task_compute(task) for task in tasks], dtype=float)
        for k in range(K):
            np.add.at(assigned, (row, placements[:, k]), task_compute[k])
        queue_ok = np.all(
            existing[None, :] + assigned <= self.plant.server_capacity[None, :] + 1e-9,
            axis=1,
        )
        if not np.any(queue_ok):
            return []

        xp_cache: list[dict[int, np.ndarray]] = []
        for k, task in enumerate(tasks):
            xp_k: dict[int, np.ndarray] = {}
            for server in candidate_lists[k]:
                com = self._commodities((task,), (int(server),))[0]
                bs = np.asarray(com.b, dtype=float)[None, :]
                if self.plant.cx.n_faces:
                    cc = (
                        np.zeros(self.plant.cx.n_faces)
                        if com.c is None
                        else np.asarray(com.c, dtype=float)
                    )
                    cs = cc[None, :]
                else:
                    cs = None
                xp_k[int(server)] = self._particular_operator.solve_many(bs, cs)[0]
            xp_cache.append(xp_k)

        m = self.plant.cx.n_edges
        Xp = np.empty((P, K, m), dtype=float)
        for k in range(K):
            Xp[:, k, :] = np.stack(
                [xp_cache[k][int(server)] for server in placements[:, k]], axis=0
            )

        cost = self._routing_cost(decision_time, tasks, placements[0])
        sabs = np.sqrt(Xp * Xp + cost.smooth_eps**2)
        load = np.sum(sabs, axis=1)
        capacity = self._batch_capacity()
        cap_violation = np.max(np.maximum(load - capacity[None, :], 0.0), axis=1)
        particular_ok = queue_ok & (cap_violation <= 2e-6)

        routing_objective = np.sum(
            0.5 * cost.q[None, :] * load * load + cost.d[None, :] * load, axis=1
        )
        if cost.commodity_linear is not None:
            routing_objective += np.sum(
                cost.commodity_linear[None, :, :] * sabs, axis=(1, 2)
            )
        routing_objective += (
            0.5 * cost.commodity_ridge * np.sum(Xp * Xp, axis=(1, 2))
        )

        cap_rate = np.maximum(np.asarray(self.plant.link_capacity, float), 1e-9)
        backlog = np.maximum(self._link_available - decision_time, 0.0)
        edge_sojourn = backlog[None, :] + load / cap_rate[None, :]
        volumes = np.asarray([self._task_volume(task) for task in tasks], dtype=float)
        network_delay = np.sum(
            (np.abs(Xp) / np.maximum(volumes[None, :, None], 1e-9))
            * edge_sojourn[:, None, :],
            axis=2,
        )
        arrivals = np.asarray([task.arrival for task in tasks], dtype=float)
        network_finish = np.maximum(arrivals[None, :], decision_time) + network_delay

        temp_server = np.broadcast_to(
            self._server_available, (P, self.plant.n_nodes)
        ).copy()
        completion = np.empty((P, K), dtype=float)
        for k in range(K):
            servers = placements[:, k]
            starts = np.maximum.reduce((
                network_finish[:, k],
                temp_server[row, servers],
                np.full(P, arrivals[k], dtype=float),
            ))
            duration = task_compute[k] / np.maximum(
                self.plant.server_speed[servers], 1e-9
            )
            completion[:, k] = starts + duration
            temp_server[row, servers] = completion[:, k]

        latency = completion - arrivals[None, :]
        deadlines = np.asarray([task.deadline for task in tasks], dtype=float)
        tardiness = np.maximum(completion - deadlines[None, :], 0.0)
        score = (
            np.sum(latency, axis=1)
            + self.tail_latency_weight * np.max(latency, axis=1)
            + self.deadline_penalty * np.sum(tardiness, axis=1)
            + self.weight_network * routing_objective
            + self.weight_energy * np.sum(load, axis=1)
        )

        candidates: list[tuple[float, tuple[int, ...], np.ndarray | None]] = []
        self._last_invariant_pruned = 0
        for idx in np.flatnonzero(particular_ok):
            candidates.append((
                float(score[idx]),
                tuple(int(x) for x in placements[idx]),
                None,
            ))

        if self.solver_mode == "harmonic" and search_mode == "feasibility_projection":





            invariant_edge = np.zeros(self.plant.cx.n_edges, dtype=bool)
            invariant_edge[_structural_bridge_edges(self.plant.cx.B1)] = True
            overload = load - capacity[None, :] > 2e-6
            invariant_blocked = queue_ok & ~particular_ok & np.any(
                overload & invariant_edge[None, :], axis=1
            )
            self._last_invariant_pruned = int(np.sum(invariant_blocked))
            self._total_invariant_pruned += self._last_invariant_pruned
            project_mask = queue_ok & ~particular_ok & ~invariant_blocked
            for idx in np.flatnonzero(project_mask):
                trial_t = tuple(int(x) for x in placements[idx])
                ev = evaluate(
                    trial_t,
                    solver_tol=self.search_solver_tol,
                    mode_override="feasibility_projection",
                )
                if ev.feasible:
                    candidates.append((
                        float(ev.objective), trial_t, ev.routing.alpha.copy()
                    ))

        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates




    def _weighted_quadratic_dual_bound(
        self,
        commodity: CommodityDemand,
        weights: np.ndarray,
        *,
        graph_relax: bool = False,
    ) -> float:
        """Certified lower bound for ``min_x sum_e weights_e*x_e^2``.

        The minimisation is over the exact equality set ``B1 x=b`` and
        ``B2.T x=c``.  Any multiplier of the equality-constrained quadratic
        dual gives a valid lower bound.  We compute a least-squares multiplier
        and subtract a small deterministic floating-point safety margin.
        """
        w = np.asarray(weights, dtype=float).reshape(-1)
        if w.size != self.plant.cx.n_edges or np.any(w <= 0):
            raise ValueError("quadratic-bound weights must be strictly positive")
        if graph_relax:
            A = np.asarray(self.plant.cx.B1, dtype=float)
            r = np.asarray(commodity.b, dtype=float)
        else:
            A = stacked_constraint(self.plant.cx)
            if self.plant.cx.n_faces:
                c = (
                    np.zeros(self.plant.cx.n_faces)
                    if commodity.c is None
                    else np.asarray(commodity.c, dtype=float)
                )
                r = np.concatenate([np.asarray(commodity.b, dtype=float), c])
            else:
                r = np.asarray(commodity.b, dtype=float)
        M = (A / w[None, :]) @ A.T
        y, *_ = np.linalg.lstsq(M, -2.0 * r, rcond=1e-12)
        dual = -0.25 * float(y @ (M @ y)) - float(y @ r)
        safety = self.certified_bound_safety * (1.0 + abs(dual))
        return max(0.0, dual - safety)

    def _weighted_l1_dual_bound(
        self,
        commodity: CommodityDemand,
        weights: np.ndarray,
        *,
        graph_relax: bool = False,
    ) -> float:
        """Certified lower bound for ``min_x sum_e weights_e*|x_e|``.

        The dual is ``max_y r^T y`` subject to ``|A^T y| <= weights``.
        A HiGHS solution is rescaled when needed so the multiplier used to
        evaluate the returned bound is explicitly dual feasible.
        """
        c = np.asarray(weights, dtype=float).reshape(-1)
        if c.size != self.plant.cx.n_edges or np.any(c < 0):
            raise ValueError("l1-bound weights must be non-negative")
        if not np.any(c > 0):
            return 0.0
        if graph_relax:
            A = np.asarray(self.plant.cx.B1, dtype=float)
            r = np.asarray(commodity.b, dtype=float)
        else:
            A = stacked_constraint(self.plant.cx)
            if self.plant.cx.n_faces:
                cc = (
                    np.zeros(self.plant.cx.n_faces)
                    if commodity.c is None
                    else np.asarray(commodity.c, dtype=float)
                )
                r = np.concatenate([np.asarray(commodity.b, dtype=float), cc])
            else:
                r = np.asarray(commodity.b, dtype=float)
        A_ub = np.vstack([A.T, -A.T])
        b_ub = np.concatenate([c, c])
        result = linprog(
            -r,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=[(None, None)] * r.size,
            method="highs",
        )
        if not result.success or result.x is None:
            return 0.0
        y = np.asarray(result.x, dtype=float)
        aty = A.T @ y
        positive = c > 1e-14
        scale = 1.0
        if np.any(positive):
            scale = max(
                scale,
                float(np.max(np.abs(aty[positive]) / c[positive])),
            )
        if np.any(~positive) and np.max(np.abs(aty[~positive]), initial=0.0) > 1e-8:
            return 0.0
        y = y / (scale * (1.0 + 10.0 * self.certified_bound_safety))
        dual = float(r @ y)
        safety = self.certified_bound_safety * (1.0 + abs(dual))
        return max(0.0, dual - safety)

    def _quadratic_l1_dual_bound(
        self,
        commodity: CommodityDemand,
        quadratic_weights: np.ndarray,
        l1_weights: np.ndarray,
        *,
        graph_relax: bool = False,
    ) -> float:
        """Fenchel-dual bound for ``min sum w*x^2 + c*|x|``.

        For ``f_e(x)=w_e x^2+c_e|x|``,
        ``f_e^*(z)=(max(|z|-c_e,0))^2/(4w_e)``.  Therefore every multiplier
        ``y`` yields a valid equality-constrained lower bound.  L-BFGS-B is
        used only to improve the multiplier; the returned value remains
        certified even when the numerical optimisation stops early.
        """
        w = np.asarray(quadratic_weights, dtype=float).reshape(-1)
        c = np.asarray(l1_weights, dtype=float).reshape(-1)
        if w.size != self.plant.cx.n_edges or c.size != w.size:
            raise ValueError("quadratic-l1 weights must match the edge count")
        if np.any(w <= 0) or np.any(c < 0):
            raise ValueError("quadratic weights must be positive and l1 weights non-negative")
        if graph_relax:
            A = np.asarray(self.plant.cx.B1, dtype=float)
            r = np.asarray(commodity.b, dtype=float)
        else:
            A = stacked_constraint(self.plant.cx)
            if self.plant.cx.n_faces:
                cc = (
                    np.zeros(self.plant.cx.n_faces)
                    if commodity.c is None
                    else np.asarray(commodity.c, dtype=float)
                )
                r = np.concatenate([np.asarray(commodity.b, dtype=float), cc])
            else:
                r = np.asarray(commodity.b, dtype=float)

        M = (A / w[None, :]) @ A.T
        y0, *_ = np.linalg.lstsq(M, -2.0 * r, rcond=1e-12)

        def objective(y: np.ndarray) -> float:
            z = A.T @ y
            excess = np.maximum(np.abs(z) - c, 0.0)
            return float(r @ y + np.sum(excess * excess / (4.0 * w)))

        def gradient(y: np.ndarray) -> np.ndarray:
            z = A.T @ y
            excess = np.maximum(np.abs(z) - c, 0.0)
            dz = np.sign(z) * excess / (2.0 * w)
            return r + A @ dz

        candidates = [np.asarray(y0, dtype=float)]
        if int(self.certified_dual_maxiter) > 0:
            result = minimize(
                objective,
                np.asarray(y0, dtype=float),
                jac=gradient,
                method="L-BFGS-B",
                options={
                    "maxiter": int(self.certified_dual_maxiter),
                    "ftol": 1e-8,
                    "gtol": 1e-6,
                },
            )
            if result.x is not None and np.all(np.isfinite(result.x)):
                candidates.append(np.asarray(result.x, dtype=float))
        best = 0.0
        for y in candidates:
            dual = -objective(y)
            safety = self.certified_bound_safety * (1.0 + abs(dual))
            best = max(best, dual - safety)
        return max(0.0, float(best))

    def _build_certified_pair_cache(
        self,
        tasks: Sequence[Task],
        decision_time: float,
    ) -> _CertifiedPairCache:
        """Cache rigorous task--server objective and invariant-load bounds."""
        K = len(tasks)
        n = self.plant.n_nodes
        m = self.plant.cx.n_edges
        candidate_lists = tuple(
            tuple(int(s) for s in self._candidate_servers(task, decision_time))
            for task in tasks
        )
        g = np.full((K, n), np.inf, dtype=float)
        q_tail = np.full((K, n), np.inf, dtype=float)
        dual_g = np.full((K, n), np.inf, dtype=float)
        dual_q = np.full((K, n), np.inf, dtype=float)
        quadratic_independent = np.full((K, n), np.inf, dtype=float)
        ridge_independent = np.full((K, n), np.inf, dtype=float)
        Xp = np.full((K, n, m), np.nan, dtype=float)
        route_energy_lb = np.full((K, n), np.nan, dtype=float)
        network_ready_lb = np.full((K, n), np.nan, dtype=float)
        service_time = np.full((K, n), np.nan, dtype=float)
        arrivals = np.asarray([float(t.arrival) for t in tasks], dtype=float)
        deadlines = np.asarray([float(t.deadline) for t in tasks], dtype=float)




        invariant_edges = _structural_bridge_edges(self.plant.cx.B1)
        invariant_load = np.full(
            (K, n, invariant_edges.size), np.inf, dtype=float
        )

        cap = np.maximum(np.asarray(self.plant.link_capacity, float), 1e-12)
        backlog = np.maximum(self._link_available - decision_time, 0.0)
        cost = self._routing_cost(decision_time, tasks, tuple(0 for _ in tasks))
        route_quad_weights = (
            0.5 * np.asarray(cost.q, float)
            + 0.5 * float(cost.commodity_ridge)
        )
        route_eps_constant = 0.5 * float(
            np.sum(np.asarray(cost.q, float) * cost.smooth_eps**2)
        )

        task_work = np.asarray([self._task_compute(t) for t in tasks], float)
        existing_work = (
            np.maximum(self._server_available - decision_time, 0.0)
            * self.plant.server_speed
        )

        graph_relax = self.certified_bound_model == "graph"
        zero_bound = self.certified_bound_model == "zero"
        if graph_relax:
            equality_matrix = np.asarray(self.plant.cx.B1, dtype=float)
        else:
            equality_matrix = stacked_constraint(self.plant.cx)
        equality_rhs = np.full((K, n, equality_matrix.shape[0]), np.nan, dtype=float)





        _quad_factor_cache: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

        def _quad_factor(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            ww = np.asarray(weights, dtype=float).reshape(-1)
            key = ww.tobytes()
            cached = _quad_factor_cache.get(key)
            if cached is None:
                M_local = (equality_matrix / ww[None, :]) @ equality_matrix.T
                pinv_local = np.linalg.pinv(M_local, rcond=1e-12)
                cached = (M_local, pinv_local)
                _quad_factor_cache[key] = cached
            return cached

        def _quad_bound_rhs(rhs: np.ndarray, weights: np.ndarray) -> float:
            M_local, pinv_local = _quad_factor(weights)
            y_local = pinv_local @ (-2.0 * np.asarray(rhs, dtype=float))
            dual_local = (
                -0.25 * float(y_local @ (M_local @ y_local))
                - float(y_local @ rhs)
            )
            safety_local = self.certified_bound_safety * (1.0 + abs(dual_local))
            return max(0.0, dual_local - safety_local)

        def _quad_l1_bound_rhs(
            rhs: np.ndarray,
            quadratic_weights: np.ndarray,
            l1_weights: np.ndarray,
        ) -> float:
            ww = np.asarray(quadratic_weights, dtype=float).reshape(-1)
            cc = np.asarray(l1_weights, dtype=float).reshape(-1)
            _M_local, pinv_local = _quad_factor(ww)
            y0_local = pinv_local @ (-2.0 * np.asarray(rhs, dtype=float))

            def objective_local(y: np.ndarray) -> float:
                z = equality_matrix.T @ y
                excess = np.maximum(np.abs(z) - cc, 0.0)
                return float(rhs @ y + np.sum(excess * excess / (4.0 * ww)))

            def gradient_local(y: np.ndarray) -> np.ndarray:
                z = equality_matrix.T @ y
                excess = np.maximum(np.abs(z) - cc, 0.0)
                dz = np.sign(z) * excess / (2.0 * ww)
                return rhs + equality_matrix @ dz

            candidates_local = [np.asarray(y0_local, dtype=float)]
            if int(self.certified_dual_maxiter) > 0:
                result_local = minimize(
                    objective_local,
                    np.asarray(y0_local, dtype=float),
                    jac=gradient_local,
                    method="L-BFGS-B",
                    options={
                        "maxiter": int(self.certified_dual_maxiter),
                        "ftol": 1e-8,
                        "gtol": 1e-6,
                    },
                )
                if result_local.x is not None and np.all(np.isfinite(result_local.x)):
                    candidates_local.append(np.asarray(result_local.x, dtype=float))
            best_local = 0.0
            for y_local in candidates_local:
                dual_local = -objective_local(y_local)
                safety_local = self.certified_bound_safety * (1.0 + abs(dual_local))
                best_local = max(best_local, dual_local - safety_local)
            return max(0.0, float(best_local))

        shared_weights = self.weight_network * 0.5 * np.asarray(cost.q, float)
        latency_weights = 1.0 / cap
        if zero_bound:
            dual_matrix_shared = np.zeros((equality_matrix.shape[0], equality_matrix.shape[0]))
            dual_matrix_latency = np.zeros_like(dual_matrix_shared)
        else:
            dual_matrix_shared = (equality_matrix / shared_weights[None, :]) @ equality_matrix.T
            dual_matrix_latency = (equality_matrix / latency_weights[None, :]) @ equality_matrix.T

        volumes = np.asarray([max(self._task_volume(t), 1e-12) for t in tasks], float)
        ridge_weights = np.full(
            m,
            self.weight_network * 0.5 * float(cost.commodity_ridge),
            dtype=float,
        )

        for k, task in enumerate(tasks):
            volume = max(self._task_volume(task), 1e-12)
            latency_quad_weights = 1.0 / (volume * cap)
            latency_linear_weights = backlog / volume
            route_only_quad_weights = self.weight_network * route_quad_weights
            route_only_linear_weights = (
                self.weight_network * np.asarray(cost.d, float)
                + self.weight_energy * np.ones(m, dtype=float)
            )
            combined_quad_weights = (
                latency_quad_weights + route_only_quad_weights
            )
            combined_linear_weights = (
                latency_linear_weights + route_only_linear_weights
            )
            if cost.commodity_linear is not None:
                commodity_route_linear = (
                    self.weight_network * cost.commodity_linear[k]
                )
                route_only_linear_weights = (
                    route_only_linear_weights + commodity_route_linear
                )
                combined_linear_weights = (
                    combined_linear_weights + commodity_route_linear
                )
            for server in candidate_lists[k]:
                commodity = self._commodities((task,), (server,))[0]
                xp = self._particular_operator.solve(commodity.b, commodity.c)
                Xp[k, server] = xp
                if graph_relax:
                    rhs = np.asarray(commodity.b, dtype=float)
                elif self.plant.cx.n_faces:
                    cc = (
                        np.zeros(self.plant.cx.n_faces)
                        if commodity.c is None
                        else np.asarray(commodity.c, dtype=float)
                    )
                    rhs = np.concatenate([np.asarray(commodity.b, dtype=float), cc])
                else:
                    rhs = np.asarray(commodity.b, dtype=float)
                equality_rhs[k, server] = rhs

                service = task_work[k] / max(
                    float(self.plant.server_speed[server]), 1e-12
                )
                service_time[k, server] = service
                if zero_bound:
                    latency_quad_lb = 0.0
                    latency_linear_lb = 0.0
                    combined_quad_lb = 0.0
                    combined_linear_lb = 0.0
                    route_only_quad_lb = 0.0
                    route_only_linear_lb = 0.0
                    latency_response_lb = 0.0
                    combined_response_lb = 0.0
                    route_response_lb = 0.0
                    ridge_lb = 0.0
                else:
                    latency_quad_lb = _quad_bound_rhs(
                        rhs, latency_quad_weights
                    )
                    latency_linear_lb = self._weighted_l1_dual_bound(
                        commodity, latency_linear_weights, graph_relax=graph_relax
                    )
                    combined_quad_lb = _quad_bound_rhs(
                        rhs, combined_quad_weights
                    )
                    combined_linear_lb = self._weighted_l1_dual_bound(
                        commodity, combined_linear_weights, graph_relax=graph_relax
                    )
                    route_only_quad_lb = _quad_bound_rhs(
                        rhs, route_only_quad_weights
                    )
                    route_only_linear_lb = self._weighted_l1_dual_bound(
                        commodity, route_only_linear_weights, graph_relax=graph_relax
                    )
                    latency_response_lb = _quad_l1_bound_rhs(
                        rhs, latency_quad_weights, latency_linear_weights
                    )
                    combined_response_lb = _quad_l1_bound_rhs(
                        rhs, combined_quad_weights, combined_linear_weights
                    )
                    route_response_lb = _quad_l1_bound_rhs(
                        rhs, route_only_quad_weights, route_only_linear_weights
                    )
                    ridge_lb = _quad_bound_rhs(rhs, ridge_weights)
                quadratic_independent[k, server] = combined_quad_lb
                ridge_independent[k, server] = ridge_lb
                latency_network_lb = max(
                    latency_quad_lb + latency_linear_lb, latency_response_lb
                )
                latency_lb = service + latency_network_lb
                tardiness_lb = max(task.arrival + latency_lb - task.deadline, 0.0)

                pair_lb = (
                    service
                    + max(
                        combined_quad_lb + combined_linear_lb,
                        combined_response_lb,
                    )
                    + self.weight_network * route_eps_constant
                    + self.deadline_penalty * tardiness_lb
                )
                pair_safety = self.certified_bound_safety * (
                    1.0 + abs(pair_lb)
                )
                dual_g[k, server] = max(0.0, pair_lb - pair_safety)
                dual_q[k, server] = max(
                    0.0,
                    latency_lb
                    - self.certified_bound_safety * (1.0 + abs(latency_lb)),
                )
                g[k, server] = dual_g[k, server]
                q_tail[k, server] = dual_q[k, server]



                network_delay_lb = latency_network_lb
                network_ready_lb[k, server] = (
                    max(float(task.arrival), decision_time) + network_delay_lb
                )
                route_energy_lb[k, server] = (
                    max(
                        route_only_quad_lb + route_only_linear_lb,
                        route_response_lb,
                    )
                    + self.weight_network * route_eps_constant
                )
                if invariant_edges.size:
                    invariant_load[k, server] = np.sqrt(
                        xp[invariant_edges] ** 2 + cost.smooth_eps**2
                    )






        tangent_route_lb = np.empty((0, K, n), dtype=float)
        tangent_route_constant = np.empty(0, dtype=float)
        tangent_network_lb = np.empty((0, K, n), dtype=float)
        tangent_network_constant = np.empty(0, dtype=float)
        tangent_count = max(0, int(self.certified_tangent_response_count))
        if not zero_bound and tangent_count > 0:
            placements = list(itertools.product(*candidate_lists))
            placements.sort(key=lambda p: (
                float(sum(g[k, int(j)] for k, j in enumerate(p))),
                tuple(int(j) for j in p),
            ))
            references: list[np.ndarray] = []
            for placement in placements[:tangent_count]:
                ref = np.sum(np.stack([
                    np.sqrt(Xp[k, int(j)] ** 2 + cost.smooth_eps**2)
                    for k, j in enumerate(placement)
                ]), axis=0)
                if not any(np.allclose(ref, old, rtol=0.0, atol=1e-12) for old in references):
                    references.append(ref)
            T = len(references)
            tangent_route_lb = np.full((T, K, n), np.inf, dtype=float)
            tangent_network_lb = np.full((T, K, n), np.inf, dtype=float)
            tangent_route_constant = np.zeros(T, dtype=float)
            tangent_network_constant = np.zeros(T, dtype=float)
            vmax = float(np.max(volumes))
            shared_route_a = self.weight_network * np.asarray(cost.q, float)
            for t_idx, ref_load in enumerate(references):
                theta_route = shared_route_a * ref_load
                positive_route = shared_route_a > 1e-14
                tangent_route_constant[t_idx] = float(np.sum(
                    np.where(
                        positive_route,
                        theta_route * theta_route
                        / np.maximum(2.0 * shared_route_a, 1e-14),
                        0.0,
                    )
                ))
                theta_network = 2.0 * ref_load / (vmax * cap)
                tangent_network_constant[t_idx] = float(np.sum(
                    ref_load * ref_load / (vmax * cap)
                ))
                for k, task in enumerate(tasks):
                    route_linear = (
                        self.weight_network * np.asarray(cost.d, float)
                        + self.weight_energy
                        + theta_route
                    )
                    if cost.commodity_linear is not None:
                        route_linear = route_linear + (
                            self.weight_network * cost.commodity_linear[k]
                        )
                    network_linear = backlog / volumes[k] + theta_network
                    for server in candidate_lists[k]:
                        commodity = self._commodities((task,), (server,))[0]
                        tangent_route_lb[t_idx, k, server] = (
                            self._quadratic_l1_dual_bound(
                                commodity,
                                ridge_weights,
                                route_linear,
                                graph_relax=graph_relax,
                            )
                        )
                        tangent_network_lb[t_idx, k, server] = (
                            self._weighted_l1_dual_bound(
                                commodity,
                                network_linear,
                                graph_relax=graph_relax,
                            )
                        )



        adjacency: list[list[int]] = [[] for _ in range(n)]
        for u, v in self.plant.cx.edges:
            adjacency[int(u)].append(int(v))
            adjacency[int(v)].append(int(u))
        parent = np.full(n, -1, dtype=int)
        order = [0]
        parent[0] = 0
        for u in order:
            for v in sorted(adjacency[u]):
                if parent[v] < 0:
                    parent[v] = u
                    order.append(v)
        children: list[list[int]] = [[] for _ in range(n)]
        for v in range(1, n):
            if parent[v] >= 0:
                children[int(parent[v])].append(v)
        sides: list[np.ndarray] = []
        for v in range(n):
            singleton = np.zeros(n, dtype=bool)
            singleton[v] = True
            sides.append(singleton)
        for root_v in range(1, n):
            side = np.zeros(n, dtype=bool)
            stack = [root_v]
            while stack:
                u = stack.pop()
                side[u] = True
                stack.extend(children[u])
            sides.append(side)
        unique: dict[tuple[int, ...], np.ndarray] = {}
        for side in sides:
            edge_ids = tuple(
                e for e, (u, v) in enumerate(self.plant.cx.edges)
                if bool(side[int(u)]) != bool(side[int(v)])
            )
            if edge_ids:
                unique.setdefault(edge_ids, side)
        cut_edges = tuple(np.asarray(ids, dtype=int) for ids in unique)
        cut_sides = tuple(np.asarray(unique[ids], dtype=bool) for ids in unique)

        return _CertifiedPairCache(
            candidate_lists=candidate_lists,
            g=g,
            q=q_tail,
            dual_g=dual_g,
            dual_q=dual_q,
            quadratic_independent=quadratic_independent,
            ridge_independent=ridge_independent,
            equality_rhs=equality_rhs,
            dual_matrix_shared=dual_matrix_shared,
            dual_matrix_latency=dual_matrix_latency,
            volumes=volumes,
            route_energy_lb=route_energy_lb,
            network_ready_lb=network_ready_lb,
            service_time=service_time,
            arrivals=arrivals,
            deadlines=deadlines,
            routing_q=np.asarray(cost.q, dtype=float),
            routing_d=np.asarray(cost.d, dtype=float),
            backlog=np.asarray(backlog, dtype=float),
            decision_time=float(decision_time),
            origins=np.asarray([int(t.origin) for t in tasks], dtype=int),
            cut_sides=cut_sides,
            cut_edges=cut_edges,
            Xp=Xp,
            invariant_load=invariant_load,
            task_work=task_work,
            existing_work=existing_work,
            invariant_edges=invariant_edges,
            tangent_route_lb=tangent_route_lb,
            tangent_route_constant=tangent_route_constant,
            tangent_network_lb=tangent_network_lb,
            tangent_network_constant=tangent_network_constant,
        )

    def _certified_admissible_servers(
        self,
        assignment: tuple[int, ...],
        cache: _CertifiedPairCache,
    ) -> tuple[np.ndarray, dict[int, tuple[int, ...]]] | None:
        assigned_work = np.zeros(self.plant.n_nodes, dtype=float)
        for k, server in enumerate(assignment):
            if server >= 0:
                assigned_work[int(server)] += cache.task_work[k]
        residual = (
            np.asarray(self.plant.server_capacity, float)
            - cache.existing_work
            - assigned_work
        )
        if np.any(residual < -1e-9):
            return None
        allowed: dict[int, tuple[int, ...]] = {}
        for k, server in enumerate(assignment):
            if server >= 0:
                continue
            servers = tuple(
                int(j)
                for j in cache.candidate_lists[k]
                if cache.task_work[k] <= residual[int(j)] + 1e-9
                and np.isfinite(cache.g[k, int(j)])
            )
            if not servers:
                return None
            allowed[k] = servers
        return residual, allowed

    def _certified_queue_completion_feasible(
        self,
        assignment: tuple[int, ...],
        cache: _CertifiedPairCache,
        residual: np.ndarray,
        allowed: dict[int, tuple[int, ...]],
    ) -> bool:
        del assignment
        if not allowed:
            return True
        remaining_work = float(sum(cache.task_work[k] for k in allowed))
        if remaining_work > float(np.sum(np.maximum(residual, 0.0))) + 1e-9:
            return False
        if not self.certified_use_queue_lp:
            return True

        variables: list[tuple[int, int]] = []
        for k in sorted(allowed):
            variables.extend((k, j) for j in allowed[k])
        nvar = len(variables)
        task_rows = {k: row for row, k in enumerate(sorted(allowed))}
        A_eq = np.zeros((len(task_rows), nvar), dtype=float)
        b_eq = np.ones(len(task_rows), dtype=float)
        A_ub = np.zeros((self.plant.n_nodes, nvar), dtype=float)
        b_ub = np.maximum(residual, 0.0).copy()
        for col, (k, j) in enumerate(variables):
            A_eq[task_rows[k], col] = 1.0
            A_ub[j, col] = cache.task_work[k]
        result = linprog(
            np.zeros(nvar),
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=(0.0, 1.0),
            method="highs",
        )
        return bool(result.success)

    def _certified_invariant_completion_feasible(
        self,
        assignment: tuple[int, ...],
        cache: _CertifiedPairCache,
        allowed: dict[int, tuple[int, ...]],
    ) -> bool:
        if not self.certified_use_invariant_certificate:
            return True
        if cache.invariant_edges.size == 0:
            return True
        load_lb = np.zeros(cache.invariant_edges.size, dtype=float)
        for k, server in enumerate(assignment):
            if server >= 0:
                load_lb += cache.invariant_load[k, int(server)]
            else:
                vals = cache.invariant_load[k, list(allowed[k]), :]
                load_lb += np.min(vals, axis=0)
        capacity = self._batch_capacity()[cache.invariant_edges]
        return bool(np.all(load_lb <= capacity + 2e-6))

    def _certified_sign_patterns(self, n_tasks: int) -> tuple[np.ndarray, ...]:
        """Deterministic sign family for coupled shared-load dual bounds.

        Global sign reversal gives the same quadratic bound, so the first
        commodity is fixed positive.  The remaining patterns are ordered by
        Hamming weight and binary value, giving all patterns for small batches
        and a deterministic subset for larger ones.
        """
        if n_tasks <= 0:
            return tuple()
        codes = list(range(1 << max(n_tasks - 1, 0)))
        codes.sort(key=lambda c: (int(c).bit_count(), c))
        patterns: list[np.ndarray] = []
        for code in codes[: int(self.certified_coupled_sign_patterns)]:
            sign = np.ones(n_tasks, dtype=float)
            for bit in range(n_tasks - 1):
                if (code >> bit) & 1:
                    sign[bit + 1] = -1.0
            patterns.append(sign)
        return tuple(patterns)

    def _certified_relaxed_aggregate_quadratic_bound(
        self,
        assignment: tuple[int, ...],
        cache: _CertifiedPairCache,
        allowed: dict[int, tuple[int, ...]],
        dual_matrix: np.ndarray,
        base_scales: np.ndarray,
    ) -> float:
        """Lower-bound a shared quadratic term over every node completion.

        For a sign vector ``sigma``, physical non-cancelling load dominates
        the signed aggregate flow.  The equality-constrained quadratic dual is
        then relaxed over the still-unassigned server choices.  At any dual
        multiplier ``y`` the worst allowed sink choice is taken explicitly,
        so every evaluated value is a valid lower bound even when the short
        fixed-point iteration has not converged.
        """
        if (
            not self.certified_use_coupled_dual
            or self.certified_bound_model == "zero"
        ):
            return 0.0
        M = np.asarray(dual_matrix, dtype=float)
        if M.size == 0:
            return 0.0
        scales0 = np.asarray(base_scales, dtype=float).reshape(-1)
        if scales0.size != len(assignment):
            raise ValueError("coupled-dual scales must match the batch size")

        best = 0.0
        patterns = self._certified_sign_patterns(len(assignment))
        for sign in patterns:
            scales = scales0 * sign
            fixed = np.zeros(M.shape[0], dtype=float)
            remaining: list[int] = []
            initial_choice: dict[int, int] = {}
            for k, server in enumerate(assignment):
                if server >= 0:
                    fixed += scales[k] * cache.equality_rhs[k, int(server)]
                else:
                    remaining.append(k)
                    initial_choice[k] = min(
                        allowed[k],
                        key=lambda j: (float(cache.g[k, int(j)]), int(j)),
                    )

            choices = dict(initial_choice)
            seen: set[tuple[int, ...]] = set()
            for _ in range(int(self.certified_coupled_dual_iterations)):
                choice_key = tuple(int(choices[k]) for k in remaining)
                if choice_key in seen:
                    break
                seen.add(choice_key)
                rhs_seed = fixed.copy()
                for k in remaining:
                    rhs_seed += scales[k] * cache.equality_rhs[k, choices[k]]
                y, *_ = np.linalg.lstsq(M, -2.0 * rhs_seed, rcond=1e-12)
                y = np.asarray(y, dtype=float)

                adverse = 0.0
                next_choices: dict[int, int] = {}
                for k in remaining:
                    vals = [
                        (
                            float(y @ (scales[k] * cache.equality_rhs[k, int(j)])),
                            int(j),
                        )
                        for j in allowed[k]
                    ]
                    val, server_j = max(vals, key=lambda item: (item[0], -item[1]))
                    adverse += val
                    next_choices[k] = server_j
                dual = (
                    -0.25 * float(y @ (M @ y))
                    - float(y @ fixed)
                    - adverse
                )
                safety = self.certified_bound_safety * (1.0 + abs(dual))
                best = max(best, dual - safety)
                choices = next_choices
        return max(0.0, float(best))

    def _certified_coupled_quadratic_increment(
        self,
        assignment: tuple[int, ...],
        cache: _CertifiedPairCache,
        allowed: dict[int, tuple[int, ...]],
    ) -> float:
        """Safe strengthening beyond the separable quadratic response bound."""
        if (
            not self.certified_use_coupled_dual
            or self.certified_bound_model == "zero"
        ):
            return 0.0

        independent = 0.0
        ridge = 0.0
        for k, server in enumerate(assignment):
            if server >= 0:
                independent += float(cache.quadratic_independent[k, int(server)])
                ridge += float(cache.ridge_independent[k, int(server)])
            else:
                servers = list(allowed[k])
                independent += float(np.min(cache.quadratic_independent[k, servers]))
                ridge += float(np.min(cache.ridge_independent[k, servers]))

        shared = self._certified_relaxed_aggregate_quadratic_bound(
            assignment,
            cache,
            allowed,
            cache.dual_matrix_shared,
            np.ones(len(assignment), dtype=float),
        )
        latency = self._certified_relaxed_aggregate_quadratic_bound(
            assignment,
            cache,
            allowed,
            cache.dual_matrix_latency,
            1.0 / np.sqrt(np.maximum(cache.volumes, 1e-12)),
        )
        alternative = shared + latency + ridge
        increment = max(0.0, alternative - independent)
        safety = self.certified_bound_safety * (1.0 + abs(increment))
        return max(0.0, increment - safety)

    def _certified_assignment_lp_bound(
        self,
        assignment: tuple[int, ...],
        cache: _CertifiedPairCache,
        allowed: dict[int, tuple[int, ...]],
    ) -> float:
        """Fractional server-capacity and tail-aware assignment lower bound.

        Every integral completion is feasible for this LP.  Fractional task
        placement can only reduce the sum of isolated harmonic response costs,
        while a shared epigraph variable lower-bounds the maximum latency term.
        The optimum is therefore admissible and couples all remaining tasks
        through the residual server capacities.
        """
        fixed_cost = 0.0
        fixed_tail = 0.0
        assigned_work = np.zeros(self.plant.n_nodes, dtype=float)
        remaining: list[int] = []
        for k, server in enumerate(assignment):
            if server >= 0:
                j = int(server)
                fixed_cost += float(cache.g[k, j])
                fixed_tail = max(fixed_tail, float(cache.q[k, j]))
                assigned_work[j] += cache.task_work[k]
            else:
                remaining.append(k)
        if not remaining:
            return fixed_cost + self.tail_latency_weight * fixed_tail
        if not self.certified_use_assignment_lp_bound:
            independent = fixed_cost + sum(
                float(np.min(cache.g[k, list(allowed[k])])) for k in remaining
            )
            tail = max(
                [fixed_tail]
                + [float(np.min(cache.q[k, list(allowed[k])])) for k in remaining]
            )
            return independent + self.tail_latency_weight * tail

        residual = (
            np.asarray(self.plant.server_capacity, float)
            - cache.existing_work
            - assigned_work
        )
        variables: list[tuple[int, int]] = []
        for k in remaining:
            variables.extend((k, int(j)) for j in allowed[k])
        n_y = len(variables)
        t_col = n_y
        c = np.zeros(n_y + 1, dtype=float)
        for col, (k, j) in enumerate(variables):
            c[col] = cache.g[k, j]
        c[t_col] = self.tail_latency_weight

        task_row = {k: row for row, k in enumerate(remaining)}
        A_eq = np.zeros((len(remaining), n_y + 1), dtype=float)
        b_eq = np.ones(len(remaining), dtype=float)
        for col, (k, _j) in enumerate(variables):
            A_eq[task_row[k], col] = 1.0

        rows: list[np.ndarray] = []
        rhs: list[float] = []
        for j in range(self.plant.n_nodes):
            row = np.zeros(n_y + 1, dtype=float)
            for col, (k, server) in enumerate(variables):
                if server == j:
                    row[col] = cache.task_work[k]
            if np.any(row[:n_y]):
                rows.append(row)
                rhs.append(max(float(residual[j]), 0.0))
        for k in remaining:
            row = np.zeros(n_y + 1, dtype=float)
            for col, (kk, j) in enumerate(variables):
                if kk == k:
                    row[col] = cache.q[k, j]
            row[t_col] = -1.0
            rows.append(row)
            rhs.append(0.0)
        row = np.zeros(n_y + 1, dtype=float)
        row[t_col] = -1.0
        rows.append(row)
        rhs.append(-fixed_tail)

        cert = verified_assignment_bound(
            cache.g, cache.q, cache.task_work, residual,
            {k: tuple(allowed[k]) for k in remaining},
            float(self.tail_latency_weight),
            fixed_cost=fixed_cost, fixed_tail=fixed_tail,
            safety=float(self.certified_boxed_dual_extra_safety),
        )
        self._certified_dual_gaps.append(cert.gap)
        self._certified_dual_rounding.append(cert.rounding_error)
        if cert.status == "solver_failure":
            return fixed_cost + self.tail_latency_weight * fixed_tail
        return max(0.0, cert.value)

    def _certified_absolute_capacity_feasible(
        self,
        assignment: tuple[int, ...],
        cache: _CertifiedPairCache,
    ) -> bool:
        """Safe LP certificate for complete-placement capacity infeasibility.

        The relaxation introduces ``z_{k,e} >= |x_{k,e}|`` with
        ``x_k=x_{p,k}+H alpha_k`` and enforces ``sum_k z_{k,e} <= C_e``.
        Because the implemented smooth non-cancelling load is at least the
        absolute load, infeasibility of this LP certifies infeasibility of the
        original routing problem.  LP feasibility is used only as a necessary
        condition and never as a feasibility claim for the original problem.
        """
        if not self.certified_use_capacity_lp:
            return True
        if any(server < 0 for server in assignment):
            return True
        K = len(assignment)
        particular_abs_load = np.sum(np.stack([
            np.abs(cache.Xp[k, int(server)])
            for k, server in enumerate(assignment)
        ]), axis=0)
        if np.all(particular_abs_load <= self._batch_capacity() + 1e-12):
            return True
        H = np.asarray(self._harmonic.H, dtype=float)
        m, beta = H.shape
        n_alpha = K * beta
        n_z = K * m
        n_var = n_alpha + n_z
        rows: list[np.ndarray] = []
        rhs: list[float] = []
        for k, server in enumerate(assignment):
            xp = np.asarray(cache.Xp[k, int(server)], dtype=float)
            for edge in range(m):
                z_col = n_alpha + k * m + edge
                row_pos = np.zeros(n_var, dtype=float)
                if beta:
                    row_pos[k * beta:(k + 1) * beta] = H[edge]
                row_pos[z_col] = -1.0
                rows.append(row_pos)
                rhs.append(float(-xp[edge]))
                row_neg = np.zeros(n_var, dtype=float)
                if beta:
                    row_neg[k * beta:(k + 1) * beta] = -H[edge]
                row_neg[z_col] = -1.0
                rows.append(row_neg)
                rhs.append(float(xp[edge]))
        capacity = self._batch_capacity()
        for edge in range(m):
            row = np.zeros(n_var, dtype=float)
            for k in range(K):
                row[n_alpha + k * m + edge] = 1.0
            rows.append(row)
            rhs.append(float(capacity[edge]))
        del rows, rhs, n_var, n_alpha, n_z, m, beta
        infeasible, cert = verified_capacity_infeasible(
            np.stack([cache.Xp[k, int(sv)] for k, sv in enumerate(assignment)]),
            np.asarray(self._harmonic.H, dtype=float),
            self._batch_capacity(),
            safety=float(self.certified_boxed_dual_extra_safety),
        )
        self._certified_capacity_certificates.append(
            (cert.status, float(cert.value), float(cert.rounding_error))
        )
        return not infeasible

    def _certified_complete_calendar_bound(
        self,
        assignment: tuple[int, ...],
        cache: _CertifiedPairCache,
    ) -> float:
        """Joint calendar lower bound for a complete server assignment.

        Isolated harmonic responses provide earliest possible network-ready
        times and minimum routing-plus-energy contributions.  Replaying those
        ready times on the persistent server calendars is monotone: any shared
        link contention can only delay readiness, and therefore cannot reduce
        the resulting completion, latency, or tardiness terms.
        """
        if (
            not self.certified_use_calendar_bound
            or any(server < 0 for server in assignment)
        ):
            return 0.0
        route_energy = 0.0
        temp_server = np.asarray(self._server_available, dtype=float).copy()
        latency = np.zeros(len(assignment), dtype=float)
        tardiness = np.zeros(len(assignment), dtype=float)





        invariant_cross_delay = np.zeros(len(assignment), dtype=float)
        invariant_route_cross = 0.0
        if cache.invariant_edges.size:
            edges = cache.invariant_edges
            inv_s = np.vstack([
                cache.invariant_load[k, int(server)]
                for k, server in enumerate(assignment)
            ])
            total_s = np.sum(inv_s, axis=0)
            cap = np.maximum(
                np.asarray(self.plant.link_capacity, dtype=float)[edges], 1e-12
            )
            for k, server in enumerate(assignment):
                abs_x = np.abs(cache.Xp[k, int(server), edges])
                other = np.maximum(total_s - inv_s[k], 0.0)
                invariant_cross_delay[k] = float(np.sum(
                    (abs_x / max(cache.volumes[k], 1e-12)) * other / cap
                ))
            pair_cross = 0.5 * (total_s * total_s - np.sum(inv_s * inv_s, axis=0))
            invariant_route_cross = self.weight_network * float(np.sum(
                cache.routing_q[edges] * pair_cross
            ))

        route_energy += invariant_route_cross
        for k, server in enumerate(assignment):
            j = int(server)
            if not (
                np.isfinite(cache.route_energy_lb[k, j])
                and np.isfinite(cache.network_ready_lb[k, j])
                and np.isfinite(cache.service_time[k, j])
            ):
                return 0.0
            route_energy += float(cache.route_energy_lb[k, j])
            start = max(
                float(cache.network_ready_lb[k, j] + invariant_cross_delay[k]),
                float(temp_server[j]),
                float(cache.arrivals[k]),
            )
            completion = start + float(cache.service_time[k, j])
            temp_server[j] = completion
            latency[k] = completion - float(cache.arrivals[k])
            tardiness[k] = max(completion - float(cache.deadlines[k]), 0.0)
        calendar_value = (
            route_energy
            + float(np.sum(latency))
            + self.tail_latency_weight * float(np.max(latency, initial=0.0))
            + self.deadline_penalty * float(np.sum(tardiness))
        )

        independent_network = np.asarray([
            max(
                float(cache.network_ready_lb[k, int(server)])
                - max(float(cache.arrivals[k]), cache.decision_time),
                0.0,
            )
            for k, server in enumerate(assignment)
        ])
        independent_route = float(sum(
            cache.route_energy_lb[k, int(server)]
            for k, server in enumerate(assignment)
        ))
        network_cut_terms: list[tuple[float, frozenset[int]]] = []
        route_cut_terms: list[tuple[float, frozenset[int]]] = []
        cap_all = np.maximum(np.asarray(self.plant.link_capacity, dtype=float), 1e-12)
        for side, edges in zip(cache.cut_sides, cache.cut_edges):
            crossing = [
                k for k, server in enumerate(assignment)
                if bool(side[int(cache.origins[k])]) != bool(side[int(server)])
            ]
            if not crossing:
                continue
            vols = cache.volumes[crossing]
            total_volume = float(np.sum(vols))
            max_volume = float(np.max(vols))
            cut_cap = float(np.sum(cap_all[edges]))
            network_quad = total_volume * total_volume / max(
                max_volume * cut_cap, 1e-12
            )
            network_linear = len(crossing) * float(np.min(cache.backlog[edges]))
            edge_set = frozenset(int(e) for e in edges)
            network_cut_terms.append((network_quad + network_linear, edge_set))

            route_quad_weights = (
                0.5 * self.weight_network * cache.routing_q[edges]
            )
            inv_weight = float(np.sum(1.0 / np.maximum(route_quad_weights, 1e-12)))
            route_quad = total_volume * total_volume / max(inv_weight, 1e-12)
            route_linear_weights = (
                self.weight_network * cache.routing_d[edges]
                + self.weight_energy
            )
            route_linear = total_volume * float(np.min(route_linear_weights))
            route_cut_terms.append((route_quad + route_linear, edge_set))

        def disjoint_cut_sum(
            terms: list[tuple[float, frozenset[int]]]
        ) -> float:



            used: set[int] = set()
            total = 0.0
            for value, edge_set in sorted(
                terms, key=lambda item: (-item[0], len(item[1]), tuple(sorted(item[1])))
            ):
                if value <= 0.0 or used.intersection(edge_set):
                    continue
                total += float(value)
                used.update(edge_set)
            return total

        network_cut_lb = disjoint_cut_sum(network_cut_terms)
        route_cut_lb = disjoint_cut_sum(route_cut_terms)
        tangent_network = 0.0
        tangent_route = 0.0
        for t_idx in range(cache.tangent_route_lb.shape[0]):
            route_value = float(sum(
                cache.tangent_route_lb[t_idx, k, int(server)]
                for k, server in enumerate(assignment)
            ) - cache.tangent_route_constant[t_idx])
            network_value = float(sum(
                cache.tangent_network_lb[t_idx, k, int(server)]
                for k, server in enumerate(assignment)
            ) - cache.tangent_network_constant[t_idx])
            tangent_route = max(tangent_route, route_value)
            tangent_network = max(tangent_network, network_value)
        total_network_lb = max(
            float(np.sum(independent_network)), network_cut_lb, tangent_network
        )
        total_route_lb = max(
            independent_route + invariant_route_cross,
            route_cut_lb,
            tangent_route,
        )
        service_sum = float(sum(
            cache.service_time[k, int(server)]
            for k, server in enumerate(assignment)
        ))
        independent_latency = np.asarray([
            max(
                float(cache.network_ready_lb[k, int(server)]),
                float(self._server_available[int(server)]),
                float(cache.arrivals[k]),
            )
            + float(cache.service_time[k, int(server)])
            - float(cache.arrivals[k])
            for k, server in enumerate(assignment)
        ])





        latency_floor = np.maximum(latency, independent_latency)
        floor_sum = float(np.sum(latency_floor))
        total_latency_lb = max(floor_sum, total_network_lb + service_sum)
        extra_latency = max(total_latency_lb - floor_sum, 0.0)
        slack = cache.deadlines - cache.arrivals
        baseline_tardiness = float(np.sum(np.maximum(latency_floor - slack, 0.0)))
        free_slack = float(np.sum(np.maximum(slack - latency_floor, 0.0)))
        tardiness_sum_lb = baseline_tardiness + max(
            extra_latency - free_slack, 0.0
        )
        tail_lb = max(
            float(np.max(latency_floor, initial=0.0)),
            total_latency_lb / max(len(assignment), 1),
        )
        aggregate_value = (
            total_route_lb
            + total_latency_lb
            + self.tail_latency_weight * tail_lb
            + self.deadline_penalty * tardiness_sum_lb
        )
        value = max(calendar_value, aggregate_value)
        safety = self.certified_bound_safety * (1.0 + abs(value))
        return max(0.0, value - safety)

    def _certified_node_bound(
        self,
        assignment: tuple[int, ...],
        cache: _CertifiedPairCache,
        allowed: dict[int, tuple[int, ...]],
    ) -> float:
        exact_base = 0.0
        exact_tail_components: list[float] = []
        dual_base = 0.0
        dual_tail_components: list[float] = []
        for k, server in enumerate(assignment):
            if server >= 0:
                exact_base += float(cache.g[k, int(server)])
                exact_tail_components.append(float(cache.q[k, int(server)]))
                dual_base += float(cache.dual_g[k, int(server)])
                dual_tail_components.append(float(cache.dual_q[k, int(server)]))
            else:
                servers = list(allowed[k])
                exact_base += float(np.min(cache.g[k, servers]))
                exact_tail_components.append(float(np.min(cache.q[k, servers])))
                dual_base += float(np.min(cache.dual_g[k, servers]))
                dual_tail_components.append(float(np.min(cache.dual_q[k, servers])))
        exact_tail = max(exact_tail_components, default=0.0)
        dual_tail = max(dual_tail_components, default=0.0)
        coupled = self._certified_coupled_quadratic_increment(
            assignment, cache, allowed
        )
        exact_lb = exact_base + self.tail_latency_weight * exact_tail
        assignment_lp_lb = self._certified_assignment_lp_bound(
            assignment, cache, allowed
        )
        coupled_lb = (
            dual_base + coupled + self.tail_latency_weight * dual_tail
        )
        calendar_lb = self._certified_complete_calendar_bound(assignment, cache)
        families = (
            ("separable", exact_lb, False),
            ("assignment_lp", assignment_lp_lb, True),
            ("coupled", coupled_lb, False),
            ("calendar", calendar_lb, False),
        )
        lb = max(v for _, v, _ in families)







        attaining = tuple(sorted(name for name, v, _ in families if v >= lb))
        verified = any(vf for name, v, vf in families if v >= lb)
        self._certified_decisive_family.append((attaining, bool(verified), float(lb)))
        return max(
            0.0,
            lb - self.certified_bound_safety * (1.0 + abs(lb)),
        )

    def _record_prune(self) -> None:
        """Attribute a prune to the family that attained the decisive maximum."""
        if self._certified_decisive_family:
            names, verified, _lb = self._certified_decisive_family[-1]
            self._certified_prune_provenance.append((names, verified))

    def _certified_next_task(
        self,
        assignment: tuple[int, ...],
        cache: _CertifiedPairCache,
        allowed: dict[int, tuple[int, ...]],
    ) -> int:
        remaining = [k for k, s in enumerate(assignment) if s < 0]
        if self.certified_branching_rule == "fixed":
            return min(remaining)

        def regret(k: int) -> tuple[float, int]:
            values = sorted(float(cache.g[k, j]) for j in allowed[k])
            delta = np.inf if len(values) == 1 else values[1] - values[0]
            return delta, -k

        return max(remaining, key=regret)

    def _canonical_response(
        self,
        placement: tuple[int, ...],
        evaluate,
    ) -> _Evaluation:
        """Registered deterministic routing response for a complete placement.

        Fixed sequence, identical for every candidate and for the final
        incumbent, INCLUDING the feasibility fallback:

          1. cold strict solve;
          2. if feasible, warm strict solve from the cold alpha;
          3. otherwise deterministic feasibility projection;
          4. strict solve from the projection;
          5. one further fixed warm pass from step 4;
          6. select the feasible result with the lower surrogate F_eps.

        Selection uses F_eps rather than the evaluated score J: selecting on J
        would make the response depend on the objective it is scored under.
        """
        def better(a, b):
            if a is None or not a.feasible:
                return b
            if b is None or not b.feasible:
                return a
            return a if float(a.routing.objective) <= float(b.routing.objective) else b

        def tag(ev, name):
            try:
                object.__setattr__(ev, "response_path", name)
            except Exception:
                pass
            return ev

        cold = evaluate(placement, solver_tol=self.final_solver_tol, mode_override=None)
        if self.solver_mode != "harmonic":
            return tag(cold, "non_harmonic")

        if cold.feasible:
            warm = evaluate(placement, warm_alpha=cold.routing.alpha,
                            solver_tol=self.final_solver_tol, mode_override=None)
            chosen = better(cold, warm)
            return tag(chosen, "cold" if chosen is cold else "warm")

        projection = evaluate(
            placement,
            solver_tol=self.search_solver_tol,
            mode_override="feasibility_projection",
        )
        if not projection.feasible:
            return self._certified_resolve(placement, tag(cold, "cold_infeasible_no_projection"), tag)
        proj_solve = evaluate(
            placement, warm_alpha=projection.routing.alpha,
            solver_tol=self.final_solver_tol, mode_override=None)
        if not proj_solve.feasible:
            return self._certified_resolve(placement, tag(proj_solve, "projection_solve_infeasible"), tag)
        proj_warm = evaluate(
            placement, warm_alpha=proj_solve.routing.alpha,
            solver_tol=self.final_solver_tol, mode_override=None)
        chosen = better(proj_solve, proj_warm)
        return tag(chosen, "projection" if chosen is proj_solve else "projection_warm")

    def _certified_resolve(self, placement, failed, tag):
        if not self.certified_solver_fallback or failed.routing.status == "server_queue_infeasible":
            return failed
        ctx = getattr(self, "_eval_context", None)
        if ctx is None:
            return failed
        tasks, decision_time = ctx
        if not self._server_queue_feasible(tasks, placement, decision_time):
            return failed
        commodities = self._commodities(tasks, placement)
        cost = self._routing_cost(decision_time, tasks, placement)
        cap = self._batch_capacity()
        bs = np.vstack([np.asarray(c.b, float) for c in commodities])
        if self.plant.cx.n_faces:
            cs = np.vstack([np.zeros(self.plant.cx.n_faces) if c.c is None else np.asarray(c.c, float)
                            for c in commodities])
        else:
            cs = None
        Xp = self._particular_operator.solve_many(bs, cs)
        H = np.asarray(self._harmonic.H, float)
        X, status, elapsed = conic_routing_check(cost, cap, Xp, H)
        self._fallback_log.append(status)
        if status == "infeasible":
            return tag(failed, "fallback_certified_infeasible")
        if status == "optimal":
            alpha = (X - Xp) @ H
            polished = self._evaluate(tasks, placement, decision_time, warm_alpha=alpha,
                                      solver_tol=self.final_solver_tol)
            if polished.feasible:
                return tag(polished, "fallback_polished")
            K = len(commodities)
            load = cost.load(X)
            sol = MultiCommoditySolution(
                X=X, X_p=Xp, alpha=alpha, load=load, objective=float(cost.value(X)),
                success=True, status="fallback_conic", method="harmonic_clarabel",
                beta_1=self.beta_1, n_commodities=K, n_edges=self.plant.cx.n_edges,
                capacity_violation=float(np.max(np.maximum(load - cap, 0.0))),
                equality_violation=float(equality_violation(self.plant.cx, list(commodities), X)),
                solve_time_s=elapsed, iterations=0)
            ev = self._evaluate(tasks, placement, decision_time, routing_override=sol)
            return tag(ev, "fallback_conic")
        return tag(failed, "fallback_unresolved")

    @staticmethod
    def _is_unresolved(ev) -> bool:
        return getattr(ev, "response_path", "") == "fallback_unresolved"

    def _certified_exact_evaluate(
        self,
        placement: tuple[int, ...],
        evaluate,
    ) -> _Evaluation:
        return self._canonical_response(placement, evaluate)

    def _certified_greedy_placement(
        self,
        cache: _CertifiedPairCache,
    ) -> tuple[int, ...] | None:
        assignment = tuple(-1 for _ in range(cache.g.shape[0]))
        while any(s < 0 for s in assignment):
            state = self._certified_admissible_servers(assignment, cache)
            if state is None:
                return None
            residual, allowed = state
            k = self._certified_next_task(assignment, cache, allowed)
            choices: list[tuple[float, int, tuple[int, ...]]] = []
            for server in allowed[k]:
                child = list(assignment)
                child[k] = int(server)
                child_t = tuple(child)
                child_state = self._certified_admissible_servers(child_t, cache)
                if child_state is None:
                    continue
                child_residual, child_allowed = child_state
                if not self._certified_queue_completion_feasible(
                    child_t, cache, child_residual, child_allowed
                ):
                    continue
                if not self._certified_invariant_completion_feasible(
                    child_t, cache, child_allowed
                ):
                    continue
                lb = self._certified_node_bound(child_t, cache, child_allowed)
                choices.append((lb, int(server), child_t))
            if not choices:
                return None
            choices.sort(key=lambda item: (item[0], item[1], item[2]))
            assignment = choices[0][2]
        return assignment

    def _certified_best_first_search(
        self,
        tasks: Sequence[Task],
        decision_time: float,
        evaluate,
    ) -> _CertifiedSearchResult:
        """Exact/anytime branch-and-bound over server placements."""
        cache = self._build_certified_pair_cache(tasks, decision_time)
        K = len(tasks)
        root = tuple(-1 for _ in range(K))
        root_state = self._certified_admissible_servers(root, cache)
        if root_state is None:
            raise InfeasibleBatchError("no server can host at least one remaining task")
        root_residual, root_allowed = root_state
        if not self._certified_queue_completion_feasible(
            root, cache, root_residual, root_allowed
        ):
            raise InfeasibleBatchError("fractional server-queue completion is infeasible")
        if not self._certified_invariant_completion_feasible(
            root, cache, root_allowed
        ):
            raise InfeasibleBatchError("root invariant-edge capacity certificate failed")
        root_lb = self._certified_node_bound(root, cache, root_allowed)

        incumbent: _Evaluation | None = None
        incumbent_place: tuple[int, ...] | None = None
        upper = np.inf
        trace: list[float] = []
        complete_evaluations = 0
        evaluated_placements: set[tuple[int, ...]] = set()

        warm_candidates: list[tuple[int, ...]] = []
        placement_product = int(
            np.prod([len(x) for x in cache.candidate_lists], dtype=np.int64)
        )
        if (
            self.certified_use_screen_warm_start
            and self.certified_screen_warm_start_size > 0
            and placement_product <= self.certified_screen_warm_start_limit
            and placement_product <= self.max_exhaustive_placements
        ):
            screen = self._accelerated_exhaustive_candidates(
                tasks, decision_time, evaluate, search_mode=None
            )
            for _score, placement, _alpha in screen[
                : int(self.certified_screen_warm_start_size)
            ]:
                if placement not in warm_candidates:
                    warm_candidates.append(placement)
        if self.certified_use_greedy_warm_start:
            greedy = self._certified_greedy_placement(cache)
            if greedy is not None and greedy not in warm_candidates:
                warm_candidates.append(greedy)
        initial = self._initial_placement(tasks, decision_time)
        if initial not in warm_candidates:
            warm_candidates.append(initial)
        fastest = int(max(self.plant.servers, key=lambda s: self.plant.server_speed[s]))
        fastest_place = tuple(fastest for _ in tasks)
        if fastest_place not in warm_candidates:
            warm_candidates.append(fastest_place)

        warm_pruned_capacity_lp = 0
        unresolved_lbs: list[float] = []
        for placement in warm_candidates:
            if not self._server_queue_feasible(tasks, placement, decision_time):
                continue
            if not self._certified_absolute_capacity_feasible(placement, cache):
                warm_pruned_capacity_lp += 1
                continue
            ev = self._certified_exact_evaluate(placement, evaluate)
            complete_evaluations += 1
            evaluated_placements.add(tuple(placement))
            if self._is_unresolved(ev):
                w_state = self._certified_admissible_servers(placement, cache)
                if w_state is not None:
                    unresolved_lbs.append(float(self._certified_node_bound(placement, cache, w_state[1])))
            if ev.feasible and (
                incumbent is None
                or ev.objective < upper - 1e-9
                or (
                    abs(ev.objective - upper) <= 1e-9
                    and (incumbent_place is None or placement < incumbent_place)
                )
            ):
                incumbent = ev
                incumbent_place = placement
                upper = float(ev.objective)
                trace.append(upper)

        if (
            self.certified_use_calendar_landscape
            and placement_product <= self.certified_calendar_landscape_limit
        ):
            landscape: list[tuple[float, tuple[int, ...]]] = []
            landscape_pruned_queue = 0
            landscape_pruned_invariant = 0
            landscape_pruned_capacity_lp = 0
            for raw in itertools.product(*cache.candidate_lists):
                placement = tuple(int(x) for x in raw)
                state = self._certified_admissible_servers(placement, cache)
                if state is None:
                    landscape_pruned_queue += 1
                    continue
                _residual, empty_allowed = state
                if not self._certified_invariant_completion_feasible(
                    placement, cache, empty_allowed
                ):
                    landscape_pruned_invariant += 1
                    continue
                if not self._certified_absolute_capacity_feasible(placement, cache):
                    landscape_pruned_capacity_lp += 1
                    continue
                lb = self._certified_node_bound(placement, cache, empty_allowed)
                landscape.append((float(lb), placement))
            landscape.sort(key=lambda item: (item[0], item[1]))

            search_start = perf_counter()
            expanded = 0
            pruned_bound = 0
            timed_out = False
            next_lower = np.inf
            for idx_land, (lb, placement) in enumerate(landscape):
                if placement in evaluated_placements:
                    continue
                if lb >= upper:
                    self._record_prune()
                    pruned_bound += sum(
                        1 for _lb2, p2 in landscape[idx_land:]
                        if p2 not in evaluated_placements
                    )
                    next_lower = upper
                    break
                if (
                    self.certified_time_budget_s is not None
                    and perf_counter() - search_start >= self.certified_time_budget_s
                ):
                    timed_out = True
                    next_lower = lb
                    break
                expanded += 1
                ev = self._certified_exact_evaluate(placement, evaluate)
                complete_evaluations += 1
                evaluated_placements.add(placement)
                if self._is_unresolved(ev):
                    unresolved_lbs.append(float(lb))
                if ev.feasible and (
                    incumbent is None
                    or ev.objective < upper - 1e-9
                    or (
                        abs(ev.objective - upper) <= 1e-9
                        and (incumbent_place is None or placement < incumbent_place)
                    )
                ):
                    incumbent = ev
                    incumbent_place = placement
                    upper = float(ev.objective)
                    trace.append(upper)
            else:
                next_lower = upper

            if incumbent is None or incumbent_place is None:
                if timed_out:
                    raise InfeasibleBatchError(
                        "certified time budget expired before a feasible incumbent was found"
                    )
                if unresolved_lbs:
                    raise UnresolvedBatchError(
                        "unresolved routing solves prevent an infeasibility certificate"
                    )
                raise InfeasibleBatchError(
                    "certified landscape proved the complete batch infeasible"
                )
            open_unresolved = [u for u in unresolved_lbs if u < upper - 1e-9]
            if open_unresolved:
                next_lower = min(next_lower, min(open_unresolved))
            optimal = not timed_out and not open_unresolved and next_lower >= upper
            lower = upper if optimal else float(min(next_lower, upper))
            gap = max(0.0, (upper - lower) / max(1.0, abs(upper)))
            return _CertifiedSearchResult(
                placement=incumbent_place,
                evaluation=incumbent,
                lower_bound=float(lower),
                upper_bound=float(upper),
                relative_gap=float(gap),
                optimal=bool(optimal),
                timed_out=bool(timed_out),
                expanded_nodes=int(expanded),
                generated_nodes=int(placement_product),
                complete_evaluations=int(complete_evaluations),
                pruned_by_bound=int(pruned_bound),
                pruned_by_queue=int(landscape_pruned_queue),
                pruned_by_invariant=int(landscape_pruned_invariant),
                pruned_by_capacity_lp=int(
                    landscape_pruned_capacity_lp + warm_pruned_capacity_lp
                ),
                max_open_nodes=int(len(landscape)),
                search_trace=tuple(trace),
                unresolved_placements=len(unresolved_lbs),
            )

        open_heap: list[tuple[float, int, tuple[int, ...]]] = []
        if root_lb < upper:
            heapq.heappush(open_heap, (root_lb, 0, root))
        generated_nodes = 1
        expanded_nodes = 0
        pruned_bound = 0
        pruned_queue = 0
        pruned_invariant = 0
        max_open = len(open_heap)
        timed_out = False
        search_start = perf_counter()

        while open_heap:
            if (
                self.certified_time_budget_s is not None
                and perf_counter() - search_start >= self.certified_time_budget_s
            ):
                timed_out = True
                break
            lb, neg_depth, assignment = heapq.heappop(open_heap)
            depth = -neg_depth
            if lb >= upper:
                self._record_prune()
                pruned_bound += 1
                continue
            state = self._certified_admissible_servers(assignment, cache)
            if state is None:
                pruned_queue += 1
                continue
            residual, allowed = state
            if not self._certified_queue_completion_feasible(
                assignment, cache, residual, allowed
            ):
                pruned_queue += 1
                continue
            if not self._certified_invariant_completion_feasible(
                assignment, cache, allowed
            ):
                pruned_invariant += 1
                continue

            expanded_nodes += 1
            if depth == K:
                placement = tuple(int(x) for x in assignment)
                ev = self._certified_exact_evaluate(placement, evaluate)
                complete_evaluations += 1
                if self._is_unresolved(ev):
                    unresolved_lbs.append(float(lb))
                if ev.feasible and (
                    incumbent is None
                    or ev.objective < upper - 1e-9
                    or (
                        abs(ev.objective - upper) <= 1e-9
                        and (incumbent_place is None or placement < incumbent_place)
                    )
                ):
                    incumbent = ev
                    incumbent_place = placement
                    upper = float(ev.objective)
                    trace.append(upper)
                continue

            k = self._certified_next_task(assignment, cache, allowed)
            children: list[tuple[float, int, tuple[int, ...]]] = []
            for server in allowed[k]:
                child = list(assignment)
                child[k] = int(server)
                child_t = tuple(child)
                generated_nodes += 1
                child_state = self._certified_admissible_servers(child_t, cache)
                if child_state is None:
                    pruned_queue += 1
                    continue
                child_residual, child_allowed = child_state
                if not self._certified_queue_completion_feasible(
                    child_t, cache, child_residual, child_allowed
                ):
                    pruned_queue += 1
                    continue
                if not self._certified_invariant_completion_feasible(
                    child_t, cache, child_allowed
                ):
                    pruned_invariant += 1
                    continue
                child_lb = self._certified_node_bound(child_t, cache, child_allowed)
                if child_lb >= upper:
                    self._record_prune()
                    pruned_bound += 1
                    continue
                children.append((child_lb, -(depth + 1), child_t))
            children.sort(key=lambda item: (item[0], item[2]))
            for child_item in children:
                heapq.heappush(open_heap, child_item)
            max_open = max(max_open, len(open_heap))

        if incumbent is None or incumbent_place is None:
            if timed_out:
                raise InfeasibleBatchError(
                    "certified time budget expired before a feasible incumbent was found"
                )
            if unresolved_lbs:
                raise UnresolvedBatchError(
                    "unresolved routing solves prevent an infeasibility certificate"
                )
            raise InfeasibleBatchError("certified search proved the complete batch infeasible")

        if open_heap and open_heap[0][0] >= upper:
            open_heap.clear()
            timed_out = False
        open_unresolved = [u for u in unresolved_lbs if u < upper - 1e-9]
        optimal = not open_heap and not timed_out and not open_unresolved
        if optimal:
            lower = upper
        else:
            cands = [upper] + open_unresolved + ([float(open_heap[0][0])] if open_heap else [])
            lower = float(min(cands))
        gap = max(0.0, (upper - lower) / max(1.0, abs(upper)))
        return _CertifiedSearchResult(
            placement=incumbent_place,
            evaluation=incumbent,
            lower_bound=float(lower),
            upper_bound=float(upper),
            relative_gap=float(gap),
            optimal=bool(optimal),
            timed_out=bool(timed_out),
            expanded_nodes=int(expanded_nodes),
            generated_nodes=int(generated_nodes),
            complete_evaluations=int(complete_evaluations),
            pruned_by_bound=int(pruned_bound),
            pruned_by_queue=int(pruned_queue),
            pruned_by_invariant=int(pruned_invariant),
            pruned_by_capacity_lp=int(warm_pruned_capacity_lp),
            max_open_nodes=int(max_open),
            search_trace=tuple(trace),
            unresolved_placements=len(unresolved_lbs),
        )


    def _realise_selected_routing(
        self,
        tasks: Sequence[Task],
        placement: tuple[int, ...],
        routing: MultiCommoditySolution,
        commit_time: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Replay a selected route from an absolute commit time.

        Existing link/server work continues while the controller computes.
        The chosen placement and route are held fixed; only the realised start
        time and persistent calendars change.  This yields a deployment-facing
        wall-clock timeline without altering the decision rule itself.
        """
        K = len(tasks)
        cap = np.maximum(np.asarray(self.plant.link_capacity, float), 1e-9)
        backlog = np.maximum(self._link_available - commit_time, 0.0)
        edge_sojourn = backlog + routing.load / cap
        volumes = np.asarray([self._task_volume(t) for t in tasks], float)
        hop_amount = np.abs(routing.X) / np.maximum(volumes[:, None], 1e-9)
        network_delay = np.sum(hop_amount * edge_sojourn[None, :], axis=1)
        arrivals = np.asarray([t.arrival for t in tasks], float)
        network_finish = np.maximum(arrivals, commit_time) + network_delay

        temp_server = self._server_available.copy()
        compute_start = np.zeros(K)
        compute_wait = np.zeros(K)
        completion = np.zeros(K)
        for k, (task, server) in enumerate(zip(tasks, placement)):
            server = int(server)
            compute_start[k] = max(network_finish[k], temp_server[server], task.arrival)
            compute_wait[k] = max(compute_start[k] - network_finish[k], 0.0)
            duration = self._task_compute(task) / max(self.plant.server_speed[server], 1e-9)
            completion[k] = compute_start[k] + duration
            temp_server[server] = completion[k]
        latency = completion - arrivals
        return network_finish, network_delay, compute_start, compute_wait, completion, latency

    def _refinement_shortlist(self, candidates):
        """Select the frozen exact-refinement shortlist.

        With no adaptive gap this is the fixed first ``harmonic_shortlist_size``
        candidates.  The R5-A4 policy always refines the first two and refines
        the third only when its workflow-feasible screen score is within the
        registered relative ambiguity band of the best score.
        """
        if self.solver_mode != "harmonic":
            return candidates[:1]
        max_size = min(int(self.harmonic_shortlist_size), len(candidates))
        if self.adaptive_shortlist_relative_gap is None:
            return candidates[:max_size]
        min_size = min(int(self.adaptive_shortlist_min_size), max_size)
        selected = list(candidates[:min_size])
        best_score = float(candidates[0][0])
        denom = max(abs(best_score), 1e-12)
        for candidate in candidates[min_size:max_size]:
            rel = (float(candidate[0]) - best_score) / denom
            if rel <= float(self.adaptive_shortlist_relative_gap) + 1e-15:
                selected.append(candidate)
            else:
                break
        return selected




    def decide_batch(self, tasks: Sequence[Task]) -> BatchDecision:
        if not tasks:
            raise ValueError("tasks must be non-empty")
        tasks = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
        decision_start = max(float(t.arrival) for t in tasks)
        t0 = perf_counter()
        routing_solve_time = 0.0
        n_routing_solves = 0

        def evaluate(
            placement: tuple[int, ...],
            warm_alpha: np.ndarray | None = None,
            solver_tol: float | None = None,
            mode_override: SolverMode | None = None,
        ) -> _Evaluation:
            nonlocal routing_solve_time, n_routing_solves
            ev = self._evaluate(
                tasks,
                placement,
                decision_start,
                warm_alpha=warm_alpha,
                solver_tol=solver_tol,
                mode_override=mode_override,
            )
            routing_solve_time += float(ev.routing.solve_time_s)
            n_routing_solves += 1
            return ev

        search_mode: SolverMode | None = None
        if self.solver_mode == "harmonic" and self.particular_screened_placement:
            search_mode = (
                "feasibility_projection"
                if self.feasibility_corrected_screening
                else "particular"
            )

        passes = 0
        pairwise_passes = 0
        refined_shortlist_size = 0
        certified_result: _CertifiedSearchResult | None = None

        if self.search_policy == "certified_best_first":
            certified_result = self._certified_best_first_search(
                tasks, decision_start, evaluate
            )
            placement = certified_result.placement
            current = certified_result.evaluation
            trace = list(certified_result.search_trace)
            if not trace:
                trace = [float(current.objective)]
            passes = certified_result.expanded_nodes
            self._last_invariant_pruned = certified_result.pruned_by_invariant
            self._total_invariant_pruned += self._last_invariant_pruned

        elif self.search_policy == "exhaustive_screen" and self.accelerated_exhaustive_screen:
            candidates = self._accelerated_exhaustive_candidates(
                tasks, decision_start, evaluate, search_mode
            )
            if not candidates:
                raise InfeasibleBatchError("accelerated exhaustive screen found no feasible placement")

            screen_best_score = float(candidates[0][0])
            trace = [screen_best_score]
            refinement_candidates = self._refinement_shortlist(candidates)
            refined_shortlist_size = len(refinement_candidates)
            best: _Evaluation | None = None
            best_place: tuple[int, ...] | None = None
            for _score, trial_t, warm_alpha in refinement_candidates:
                exact_ev = evaluate(
                    trial_t,
                    warm_alpha=warm_alpha,
                    solver_tol=(
                        self.shortlist_solver_tol
                        if self.solver_mode == "harmonic"
                        else self.search_solver_tol
                    ),
                    mode_override=None,
                )
                if not exact_ev.feasible:
                    continue
                if (
                    best is None
                    or exact_ev.objective < best.objective - 1e-9
                    or (
                        abs(exact_ev.objective - best.objective) <= 1e-9
                        and (best_place is None or trial_t < best_place)
                    )
                ):
                    best = exact_ev
                    best_place = trial_t
            if best is None or best_place is None:
                raise InfeasibleBatchError("accelerated shortlist refinement found no feasible placement")
            placement = best_place
            current = best
            if abs(current.objective - screen_best_score) > 1e-12:
                trace.append(current.objective)
            passes = 1

        else:

            placement = self._initial_placement(tasks, decision_start)
            current = evaluate(
                placement,
                solver_tol=self.search_solver_tol,
                mode_override=search_mode,
            )
            if not current.feasible:
                fastest = int(
                    max(self.plant.servers, key=lambda s: self.plant.server_speed[s])
                )
                placement = tuple(fastest for _ in tasks)
                current = evaluate(
                    placement,
                    solver_tol=self.search_solver_tol,
                    mode_override=search_mode,
                )
            if not current.feasible:
                raise InfeasibleBatchError(
                    "No feasible placement/routing found. Increase routing_window, "
                    "server_capacity, or reduce batch_size/load."
                )

            trace = [current.objective]

            if self.search_policy == "exhaustive_screen":
                candidate_lists = [
                    self._candidate_servers(task, decision_start) for task in tasks
                ]
                n_placements = int(
                    np.prod([len(c) for c in candidate_lists], dtype=np.int64)
                )
                if n_placements > self.max_exhaustive_placements:
                    raise RuntimeError(
                        f"exhaustive screen requires {n_placements} placements, above "
                        f"max_exhaustive_placements={self.max_exhaustive_placements}"
                    )
                screen_candidates: list[
                    tuple[float, tuple[int, ...], _Evaluation]
                ] = []
                if current.feasible:
                    screen_candidates.append(
                        (float(current.objective), placement, current)
                    )
                for trial in itertools.product(*candidate_lists):
                    trial_t = tuple(int(x) for x in trial)
                    if trial_t == placement:
                        continue
                    ev = evaluate(
                        trial_t,
                        solver_tol=self.search_solver_tol,
                        mode_override=search_mode,
                    )
                    if ev.feasible:
                        screen_candidates.append((float(ev.objective), trial_t, ev))
                if not screen_candidates:
                    raise RuntimeError("exhaustive screen found no feasible placement")
                screen_candidates.sort(key=lambda x: (x[0], x[1]))
                best = screen_candidates[0][2]
                best_place = screen_candidates[0][1]
                refined_shortlist_size = 1

                if self.solver_mode == "harmonic" and self.harmonic_shortlist_size > 1:
                    best = None
                    best_place = None
                    refinement_candidates = self._refinement_shortlist(screen_candidates)
                    refined_shortlist_size = len(refinement_candidates)
                    for _score, trial_t, screen_ev in refinement_candidates:
                        exact_ev = evaluate(
                            trial_t,
                            warm_alpha=screen_ev.routing.alpha,
                            solver_tol=self.shortlist_solver_tol,
                            mode_override=None,
                        )
                        if exact_ev.feasible and (
                            best is None
                            or exact_ev.objective < best.objective - 1e-9
                        ):
                            best = exact_ev
                            best_place = trial_t
                    if best is None or best_place is None:
                        raise RuntimeError(
                            "harmonic shortlist refinement found no feasible placement"
                        )
                passes = 1
                if best_place != placement:
                    placement = best_place
                    current = best
                    trace.append(current.objective)
                else:
                    current = best
            else:
                for _ in range(self.max_coordinate_passes):
                    passes += 1
                    changed = False
                    for k, task in enumerate(tasks):
                        best = current
                        best_place = placement
                        for server in self._candidate_servers(task, decision_start):
                            if server == placement[k]:
                                continue
                            trial = list(placement)
                            trial[k] = int(server)
                            trial_t = tuple(trial)
                            ev = evaluate(
                                trial_t,
                                warm_alpha=current.routing.alpha,
                                solver_tol=self.search_solver_tol,
                                mode_override=search_mode,
                            )
                            if ev.feasible and ev.objective < best.objective - 1e-9:
                                best = ev
                                best_place = trial_t
                        if best_place != placement:
                            placement = best_place
                            current = best
                            trace.append(current.objective)
                            changed = True
                    if not changed:
                        break

                if self.pairwise_refinement and len(tasks) >= 2:
                    for _ in range(self.max_pairwise_passes):
                        pairwise_passes += 1
                        best = current
                        best_place = placement
                        for i in range(len(tasks)):
                            cand_i = self._candidate_servers(tasks[i], decision_start)
                            for j in range(i + 1, len(tasks)):
                                cand_j = self._candidate_servers(
                                    tasks[j], decision_start
                                )
                                for server_i in cand_i:
                                    for server_j in cand_j:
                                        if (
                                            server_i == placement[i]
                                            and server_j == placement[j]
                                        ):
                                            continue
                                        trial = list(placement)
                                        trial[i] = int(server_i)
                                        trial[j] = int(server_j)
                                        trial_t = tuple(trial)
                                        ev = evaluate(
                                            trial_t,
                                            warm_alpha=current.routing.alpha,
                                            solver_tol=self.search_solver_tol,
                                            mode_override=search_mode,
                                        )
                                        if (
                                            ev.feasible
                                            and ev.objective < best.objective - 1e-9
                                        ):
                                            best = ev
                                            best_place = trial_t
                        if best_place == placement:
                            break
                        placement = best_place
                        current = best
                        trace.append(current.objective)


        current = self._canonical_response(placement, evaluate)
        if not current.feasible:
            raise RuntimeError("Final strict-tolerance routing refinement failed")
        if certified_result is not None:
            certified_result.evaluation = current
            certified_result.upper_bound = float(current.objective)
            if certified_result.optimal:
                certified_result.lower_bound = float(current.objective)
                certified_result.relative_gap = 0.0
            else:
                certified_result.lower_bound = min(
                    float(certified_result.lower_bound), float(current.objective)
                )
                certified_result.relative_gap = max(
                    0.0,
                    (
                        float(current.objective)
                        - float(certified_result.lower_bound)
                    )
                    / max(1.0, abs(float(current.objective))),
                )

        decision_elapsed = perf_counter() - t0
        applied_overhead = (
            decision_elapsed
            if self.decision_overhead_override_s is None
            else float(self.decision_overhead_override_s)
        )
        decision_ready = decision_start + applied_overhead
        execution = self._realise_selected_routing(
            tasks, placement, current.routing, decision_start
        )
        wall = self._realise_selected_routing(
            tasks, placement, current.routing, decision_ready
        )
        (exec_nf, exec_nd, exec_cs, exec_cw, exec_comp, exec_lat) = execution
        (wall_nf, wall_nd, wall_cs, wall_cw, wall_comp, wall_lat) = wall

        if self.timeline_mode == "wall_clock":
            commit_time = decision_ready
            selected_nf, selected_nd = wall_nf, wall_nd
            selected_cs, selected_cw = wall_cs, wall_cw
            selected_comp, selected_lat = wall_comp, wall_lat
        else:
            commit_time = decision_start
            selected_nf, selected_nd = exec_nf, exec_nd
            selected_cs, selected_cw = exec_cs, exec_cw
            selected_comp, selected_lat = exec_comp, exec_lat

        edge_start = np.maximum(self._link_available, commit_time)
        self._link_available = edge_start + current.routing.load / np.maximum(
            self.plant.link_capacity, 1e-9
        )

        decisions: list[DynamicDecision] = []
        for k, task in enumerate(tasks):
            server = int(placement[k])
            self._server_available[server] = selected_comp[k]
            com = self._commodities([task], [server])[0]
            wf_v = 0.0
            if self.plant.cx.n_faces:
                target = (
                    np.zeros(self.plant.cx.n_faces) if com.c is None else com.c
                )
                wf_v = float(
                    np.linalg.norm(
                        self.plant.cx.B2.T @ current.routing.X[k] - target
                    )
                )
            decisions.append(
                DynamicDecision(
                    task_id=task.task_id,
                    workflow_id=task.workflow_id,
                    source=task.origin,
                    server=server,
                    arrival=task.arrival,
                    network_finish=float(selected_nf[k]),
                    network_delay=float(selected_nd[k]),
                    compute_start=float(selected_cs[k]),
                    compute_wait=float(selected_cw[k]),
                    completion=float(selected_comp[k]),
                    latency=float(selected_lat[k]),
                    deadline=task.deadline,
                    met_deadline=bool(selected_comp[k] <= task.deadline),
                    data_volume=self._task_volume(task),
                    compute_load=self._task_compute(task),
                    commodity_flow=current.routing.X[k].copy(),
                    workflow_violation=wf_v,
                    decision_overhead_s=float(applied_overhead),
                    execution_network_delay=float(exec_nd[k]),
                    wall_network_delay=float(wall_nd[k]),
                    execution_completion=float(exec_comp[k]),
                    wall_completion=float(wall_comp[k]),
                    execution_latency=float(exec_lat[k]),
                    wall_latency=float(wall_lat[k]),
                    met_deadline_execution=bool(exec_comp[k] <= task.deadline),
                    met_deadline_wall=bool(wall_comp[k] <= task.deadline),
                )
            )

        deadlines = np.asarray([t.deadline for t in tasks], float)
        tardiness = np.maximum(selected_comp - deadlines, 0.0)
        realised_objective = float(
            np.sum(selected_lat)
            + self.tail_latency_weight * float(np.max(selected_lat))
            + self.deadline_penalty * np.sum(tardiness)
            + self.weight_network * current.routing.objective
            + self.weight_energy * float(np.sum(current.routing.load))
        )
        out = BatchDecision(
            batch_id=self._batch_counter,
            task_ids=tuple(t.task_id for t in tasks),
            placement=placement,
            solver_mode=self.solver_mode,
            objective=current.objective,
            routing_objective=current.routing.objective,
            routing_gain=current.routing_gain,
            harmonic_opportunity=current.harmonic_opportunity,
            beta_1=self.beta_1,
            reduced_dimension=current.routing.reduced_dimension,
            full_dimension=current.routing.full_dimension,
            capacity_violation=current.routing.capacity_violation,
            equality_violation=current.routing.equality_violation,
            coordinate_iterations=passes,
            decision_time_s=decision_elapsed,
            monotone_trace=tuple(trace),
            decisions=tuple(decisions),
            timeline_mode=self.timeline_mode,
            decision_start_time=decision_start,
            decision_ready_time=decision_ready,
            routing_solve_time_s=routing_solve_time,
            nonrouting_decision_time_s=max(
                decision_elapsed - routing_solve_time, 0.0
            ),
            n_routing_solves=n_routing_solves,
            realised_objective=realised_objective,
            applied_decision_overhead_s=float(applied_overhead),
            pairwise_iterations=pairwise_passes,
            screen_shortlist_size=refined_shortlist_size,
            invariant_pruned_candidates=int(self._last_invariant_pruned),
            original_batch_size=len(tasks),
            certified_lower_bound=(
                float(certified_result.lower_bound)
                if certified_result is not None else np.nan
            ),
            certified_upper_bound=(
                float(certified_result.upper_bound)
                if certified_result is not None else np.nan
            ),
            certified_relative_gap=(
                float(certified_result.relative_gap)
                if certified_result is not None else np.nan
            ),
            certified_optimal=(
                bool(certified_result.optimal)
                if certified_result is not None else False
            ),
            certified_timed_out=(
                bool(certified_result.timed_out)
                if certified_result is not None else False
            ),
            certified_expanded_nodes=(
                int(certified_result.expanded_nodes)
                if certified_result is not None else 0
            ),
            certified_generated_nodes=(
                int(certified_result.generated_nodes)
                if certified_result is not None else 0
            ),
            certified_complete_evaluations=(
                int(certified_result.complete_evaluations)
                if certified_result is not None else 0
            ),
            certified_pruned_by_bound=(
                int(certified_result.pruned_by_bound)
                if certified_result is not None else 0
            ),
            certified_pruned_by_queue=(
                int(certified_result.pruned_by_queue)
                if certified_result is not None else 0
            ),
            certified_pruned_by_invariant=(
                int(certified_result.pruned_by_invariant)
                if certified_result is not None else 0
            ),
            certified_pruned_by_capacity_lp=(
                int(certified_result.pruned_by_capacity_lp)
                if certified_result is not None else 0
            ),
            certified_max_open_nodes=(
                int(certified_result.max_open_nodes)
                if certified_result is not None else 0
            ),
        )
        self._batch_counter += 1
        return out

    def run(self, tasks: Sequence[Task]) -> list[BatchDecision]:
        tasks = sorted(tasks, key=lambda t: (t.arrival, t.task_id))
        out: list[BatchDecision] = []

        def process(chunk: Sequence[Task], depth: int = 0) -> None:
            try:
                decision = self.decide_batch(chunk)
                decision.split_depth = int(depth)
                decision.original_batch_size = int(len(chunk))
                out.append(decision)
            except InfeasibleBatchError:
                if not self.split_infeasible_batches or len(chunk) <= 1:
                    raise


                self._split_event_count += 1
                self._max_split_depth = max(self._max_split_depth, depth + 1)
                cut = (len(chunk) + 1) // 2
                process(chunk[:cut], depth + 1)
                process(chunk[cut:], depth + 1)

        for start in range(0, len(tasks), self.batch_size):
            process(tasks[start:start + self.batch_size], 0)
        return out


def summarise_dynamic_run(
    batches: Sequence[BatchDecision],
    plant: Plant,
) -> DynamicRunMetrics:
    decisions = [d for b in batches for d in b.decisions]
    lat = np.asarray([d.latency for d in decisions], dtype=float)
    net = np.asarray([d.network_delay for d in decisions], dtype=float)
    cwait = np.asarray([d.compute_wait for d in decisions], dtype=float)
    exec_lat = np.asarray([d.execution_latency for d in decisions], dtype=float)
    wall_lat = np.asarray([d.wall_latency for d in decisions], dtype=float)
    misses = sum(not d.met_deadline for d in decisions)
    exec_misses = sum(not d.met_deadline_execution for d in decisions)
    wall_misses = sum(not d.met_deadline_wall for d in decisions)
    max_util = 0.0
    for b in batches:
        if b.decisions:
            X = np.vstack([d.commodity_flow for d in b.decisions])
            load = shared_physical_load(X)
            max_util = max(max_util, float(np.max(load / np.maximum(plant.link_capacity, 1e-9))))
    if lat.size == 0:
        lat = exec_lat = wall_lat = np.zeros(1)
    mean_decision = float(np.mean([b.decision_time_s for b in batches])) if batches else 0.0
    return DynamicRunMetrics(
        n_tasks=len(decisions), n_batches=len(batches),
        deadline_miss_rate=misses / max(len(decisions), 1),
        p50_latency=float(np.percentile(lat, 50)),
        p95_latency=float(np.percentile(lat, 95)),
        p99_latency=float(np.percentile(lat, 99)),
        mean_latency=float(np.mean(lat)),
        mean_network_delay=float(np.mean(net)) if net.size else 0.0,
        p95_network_delay=float(np.percentile(net, 95)) if net.size else 0.0,
        mean_compute_wait=float(np.mean(cwait)) if cwait.size else 0.0,
        total_routing_objective=float(sum(b.routing_objective for b in batches)),
        total_routing_gain=float(sum(b.routing_gain for b in batches)),
        mean_harmonic_opportunity=float(np.mean([b.harmonic_opportunity for b in batches])) if batches else 0.0,
        max_link_utilisation=max_util,
        mean_decision_time_ms=1000.0 * mean_decision,
        beta_1=batches[0].beta_1 if batches else 0,
        mean_reduced_dimension=float(np.mean([b.reduced_dimension for b in batches])) if batches else 0.0,
        mean_full_dimension=float(np.mean([b.full_dimension for b in batches])) if batches else 0.0,
        capacity_violations=sum(b.capacity_violation > 2e-6 for b in batches),
        workflow_violations=sum(d.workflow_violation > 2e-6 for d in decisions),
        execution_deadline_miss_rate=exec_misses / max(len(decisions), 1),
        execution_p95_latency=float(np.percentile(exec_lat, 95)),
        execution_mean_latency=float(np.mean(exec_lat)),
        wall_deadline_miss_rate=wall_misses / max(len(decisions), 1),
        wall_p95_latency=float(np.percentile(wall_lat, 95)),
        wall_mean_latency=float(np.mean(wall_lat)),
        mean_routing_solve_time_ms=1000.0 * float(np.mean([b.routing_solve_time_s for b in batches])) if batches else 0.0,
        mean_nonrouting_decision_time_ms=1000.0 * float(np.mean([b.nonrouting_decision_time_s for b in batches])) if batches else 0.0,
        mean_decision_overhead_per_task_ms=(1000.0 * sum(b.decision_time_s for b in batches) / max(len(decisions), 1)),
    )


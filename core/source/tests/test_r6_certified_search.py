import itertools

import numpy as np
import pytest

from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine
from harmonic_coop.final_policy import (
    R6_SEARCH_POLICY,
    r6_certified_policy_kwargs,
)
from harmonic_coop.scenario import build_plant, generate_task_stream


def _instance(seed: int, *, n_servers: int = 3, n_tasks: int = 3):
    plant = build_plant(
        n_servers=n_servers,
        n_gateways=1,
        n_workflows=2,
        workflow_len=3,
        connectivity=0.30,
        seed=100 + seed,
    )
    tasks = tuple(
        sorted(
            generate_task_stream(
                plant,
                n_tasks=n_tasks,
                horizon=1.0,
                load_scale=0.32,
                deadline_slack=7.0,
                seed=200 + seed,
            ),
            key=lambda t: (t.arrival, t.task_id),
        )
    )
    return plant, tasks


def _engine(plant, *, time_budget_s=None):
    return DynamicHarmonicOffloadingEngine(
        plant=plant,
        solver_mode="harmonic",
        batch_size=3,
        routing_window=2.0,
        **r6_certified_policy_kwargs(
            "harmonic", time_budget_s=time_budget_s
        ),
    )


def _oracle(engine, tasks):
    decision_time = max(t.arrival for t in tasks)
    best_obj = np.inf
    best_place = None
    best_ev = None

    def evaluate(
        placement,
        warm_alpha=None,
        solver_tol=None,
        mode_override=None,
    ):
        return engine._evaluate(
            tasks,
            placement,
            decision_time,
            warm_alpha=warm_alpha,
            solver_tol=solver_tol,
            mode_override=mode_override,
        )

    candidate_lists = [
        engine._candidate_servers(task, decision_time) for task in tasks
    ]
    for placement in itertools.product(*candidate_lists):
        placement = tuple(int(x) for x in placement)
        ev = engine._certified_exact_evaluate(placement, evaluate)
        if ev.feasible and (
            ev.objective < best_obj - 1e-8
            or (
                abs(ev.objective - best_obj) <= 1e-8
                and (best_place is None or placement < best_place)
            )
        ):
            best_obj = float(ev.objective)
            best_place = placement
            best_ev = ev
    return best_place, best_obj, best_ev


def test_r6_policy_selects_certified_best_first():
    kw = r6_certified_policy_kwargs("harmonic")
    assert kw["search_policy"] == R6_SEARCH_POLICY == "certified_best_first"
    assert kw["candidate_pool"] is None
    assert kw["certified_time_budget_s"] is None
    assert kw["certified_use_queue_lp"] is False
    assert kw["tail_latency_weight"] == 0.5


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_certified_search_matches_exhaustive_exact_oracle(seed):
    plant, tasks = _instance(seed)
    oracle_engine = _engine(plant)
    oracle_place, oracle_obj, _ = _oracle(oracle_engine, tasks)
    assert oracle_place is not None

    certified = _engine(plant).decide_batch(tasks)
    assert certified.placement == oracle_place
    assert certified.objective == pytest.approx(oracle_obj, abs=2e-4)
    assert certified.certified_optimal is True
    assert certified.certified_relative_gap == pytest.approx(0.0, abs=1e-12)
    assert certified.certified_lower_bound == pytest.approx(
        certified.certified_upper_bound, abs=1e-12
    )
    assert certified.capacity_violation <= 2e-6
    assert certified.equality_violation <= 2e-7


@pytest.mark.parametrize("seed", [4, 5])
def test_node_bounds_are_admissible_on_all_depth_one_branches(seed):
    plant, tasks = _instance(seed)
    eng = _engine(plant)
    decision_time = max(t.arrival for t in tasks)
    cache = eng._build_certified_pair_cache(tasks, decision_time)

    exact = {}

    def evaluate(
        placement,
        warm_alpha=None,
        solver_tol=None,
        mode_override=None,
    ):
        return eng._evaluate(
            tasks,
            placement,
            decision_time,
            warm_alpha=warm_alpha,
            solver_tol=solver_tol,
            mode_override=mode_override,
        )

    for placement in itertools.product(*cache.candidate_lists):
        placement = tuple(int(x) for x in placement)
        ev = eng._certified_exact_evaluate(placement, evaluate)
        if ev.feasible:
            exact[placement] = float(ev.objective)
    assert exact

    nodes = [tuple(-1 for _ in tasks)]
    for k in range(len(tasks)):
        for server in cache.candidate_lists[k]:
            node = [-1 for _ in tasks]
            node[k] = int(server)
            nodes.append(tuple(node))

    for node in nodes:
        state = eng._certified_admissible_servers(node, cache)
        completions = [
            obj
            for placement, obj in exact.items()
            if all(s < 0 or placement[k] == s for k, s in enumerate(node))
        ]
        if state is None:
            assert not completions
            continue
        residual, allowed = state
        queue_ok = eng._certified_queue_completion_feasible(
            node, cache, residual, allowed
        )
        invariant_ok = eng._certified_invariant_completion_feasible(
            node, cache, allowed
        )
        if not queue_ok or not invariant_ok:
            assert not completions
            continue
        lb = eng._certified_node_bound(node, cache, allowed)
        if completions:
            assert lb <= min(completions) + 1e-7


def test_certified_search_is_deterministic():
    plant, tasks = _instance(6)
    first = _engine(plant).decide_batch(tasks)
    second = _engine(plant).decide_batch(tasks)
    assert first.placement == second.placement
    assert first.objective == pytest.approx(second.objective, abs=1e-10)
    assert first.monotone_trace == pytest.approx(second.monotone_trace, abs=1e-10)
    assert first.certified_expanded_nodes == second.certified_expanded_nodes
    assert first.certified_generated_nodes == second.certified_generated_nodes
    assert first.certified_complete_evaluations == second.certified_complete_evaluations


def test_anytime_certificate_brackets_exhaustive_optimum():
    plant, tasks = _instance(7, n_servers=4)
    oracle_engine = _engine(plant)
    oracle_place, oracle_obj, _ = _oracle(oracle_engine, tasks)
    assert oracle_place is not None

    anytime = _engine(plant, time_budget_s=1e-12).decide_batch(tasks)
    assert anytime.certified_timed_out is True
    assert anytime.certified_optimal is False
    assert anytime.certified_lower_bound <= oracle_obj + 1e-7
    assert oracle_obj <= anytime.certified_upper_bound + 2e-4
    expected = (
        anytime.certified_upper_bound - anytime.certified_lower_bound
    ) / max(1.0, abs(anytime.certified_upper_bound))
    assert anytime.certified_relative_gap == pytest.approx(expected, abs=1e-10)
    assert anytime.capacity_violation <= 2e-6
    assert anytime.equality_violation <= 2e-7

@pytest.mark.parametrize("seed", [8, 9])
def test_calendar_bound_is_admissible_for_every_complete_placement(seed):
    plant, tasks = _instance(seed, n_servers=3, n_tasks=3)
    eng = _engine(plant)
    decision_time = max(t.arrival for t in tasks)
    cache = eng._build_certified_pair_cache(tasks, decision_time)

    def evaluate(
        placement,
        warm_alpha=None,
        solver_tol=None,
        mode_override=None,
    ):
        return eng._evaluate(
            tasks,
            placement,
            decision_time,
            warm_alpha=warm_alpha,
            solver_tol=solver_tol,
            mode_override=mode_override,
        )

    checked = 0
    for raw in itertools.product(*cache.candidate_lists):
        placement = tuple(int(x) for x in raw)
        state = eng._certified_admissible_servers(placement, cache)
        if state is None:
            continue
        _residual, allowed = state
        if not eng._certified_invariant_completion_feasible(
            placement, cache, allowed
        ):
            continue
        ev = eng._certified_exact_evaluate(placement, evaluate)
        if not ev.feasible:
            continue
        calendar_lb = eng._certified_complete_calendar_bound(placement, cache)
        node_lb = eng._certified_node_bound(placement, cache, allowed)
        assert calendar_lb <= ev.objective + 1e-7
        assert node_lb <= ev.objective + 1e-7
        checked += 1
    assert checked > 0


def test_calendar_bound_ablation_is_explicit_and_safe():
    plant, tasks = _instance(10)
    full = _engine(plant).decide_batch(tasks)
    kwargs = r6_certified_policy_kwargs("harmonic")
    kwargs["certified_use_calendar_bound"] = False
    ablated_engine = DynamicHarmonicOffloadingEngine(
        plant=plant,
        solver_mode="harmonic",
        batch_size=3,
        routing_window=2.0,
        **kwargs,
    )
    ablated = ablated_engine.decide_batch(tasks)
    assert ablated.placement == full.placement
    assert ablated.objective == pytest.approx(full.objective, abs=2e-4)
    assert ablated.certified_optimal is True


def test_absolute_capacity_lp_safely_rejects_known_infeasible_placement():
    from r5a1_screening_candidate_audit import AuditSpec, build_instance

    plant, tasks, kwargs, link_state, server_state = build_instance(
        AuditSpec(K=4, n_servers=4), 1231, "very_tight_loaded"
    )
    engine = DynamicHarmonicOffloadingEngine(
        plant=plant,
        solver_mode="harmonic",
        **{
            **kwargs,
            **r6_certified_policy_kwargs("harmonic"),
            "routing_window": kwargs["routing_window"],
            "precomputed_harmonic": kwargs["precomputed_harmonic"],
            "backlog_cost": kwargs["backlog_cost"],
        },
    )
    engine._link_available = np.asarray(link_state, dtype=float).copy()
    engine._server_available = np.asarray(server_state, dtype=float).copy()
    tasks = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    decision_time = max(t.arrival for t in tasks)
    cache = engine._build_certified_pair_cache(tasks, decision_time)
    placement = (3, 15, 0, 12)
    assert engine._certified_absolute_capacity_feasible(placement, cache) is False

    def evaluate(
        placement,
        warm_alpha=None,
        solver_tol=None,
        mode_override=None,
    ):
        return engine._evaluate(
            tasks,
            placement,
            decision_time,
            warm_alpha=warm_alpha,
            solver_tol=solver_tol,
            mode_override=mode_override,
        )

    exact = engine._certified_exact_evaluate(placement, evaluate)
    assert exact.feasible is False

import numpy as np
import pytest

from harmonic_coop.final_policy import (
    R5A8_HARMONIC_SHORTLIST_SIZE,
    R5A8_TAIL_LATENCY_WEIGHT,
    r5a8_final_policy_kwargs,
)
from r5a1_screening_candidate_audit import AuditSpec, build_instance, make_engine


def test_r5a8_policy_applies_symmetric_tail_weight_and_fixed_top3():
    h = r5a8_final_policy_kwargs("harmonic", timeline_mode="wall_clock")
    p = r5a8_final_policy_kwargs("particular", timeline_mode="wall_clock")
    assert h["tail_latency_weight"] == p["tail_latency_weight"] == R5A8_TAIL_LATENCY_WEIGHT == 0.5
    assert h["harmonic_shortlist_size"] == R5A8_HARMONIC_SHORTLIST_SIZE == 3
    assert h["adaptive_shortlist_min_size"] == 3
    assert h["adaptive_shortlist_relative_gap"] is None
    assert p["harmonic_shortlist_size"] == 1
    assert h["timeline_mode"] == p["timeline_mode"] == "wall_clock"


def test_tail_term_changes_only_outer_score_for_fixed_route_and_placement():
    plant, tasks, kwargs, link_state, server_state = build_instance(AuditSpec(), 2531, "nominal")
    placement = tuple(int(plant.servers[i % len(plant.servers)]) for i in range(len(tasks)))
    e0 = make_engine(plant, kwargs, link_state, server_state, candidate_pool=None)
    e1 = make_engine(plant, kwargs, link_state, server_state, candidate_pool=None)
    e0.tail_latency_weight = 0.0
    e1.tail_latency_weight = 0.5
    a = e0._evaluate(tasks, placement, max(t.arrival for t in tasks), solver_tol=1e-7)
    b = e1._evaluate(tasks, placement, max(t.arrival for t in tasks), solver_tol=1e-7)
    assert a.feasible and b.feasible
    assert np.allclose(a.routing.X, b.routing.X, atol=1e-9, rtol=1e-9)
    assert np.allclose(a.latency, b.latency, atol=1e-10, rtol=1e-10)
    assert b.objective - a.objective == pytest.approx(0.5 * float(np.max(a.latency)), abs=1e-9)


def test_tail_weight_must_be_nonnegative():
    plant, _tasks, kwargs, _link_state, _server_state = build_instance(AuditSpec(), 2532, "nominal")
    with pytest.raises(ValueError, match="tail_latency_weight"):
        make_engine(plant, {**kwargs, "tail_latency_weight": -0.1}, np.zeros(plant.cx.n_edges), np.zeros(plant.n_nodes), candidate_pool=None)


def test_r5a8_fixed_top3_recovers_registered_rank3_case():
    plant, tasks, kwargs, link_state, server_state = build_instance(AuditSpec(), 2530, "tight")
    eng = make_engine(plant, kwargs, link_state, server_state, candidate_pool=None)
    for key, value in r5a8_final_policy_kwargs("harmonic").items():
        setattr(eng, key, value)
    batch = eng.decide_batch(tasks)
    assert batch.placement == (8, 12, 3)
    assert batch.screen_shortlist_size == 3
    assert batch.capacity_violation <= 2e-6
    assert batch.equality_violation <= 2e-7

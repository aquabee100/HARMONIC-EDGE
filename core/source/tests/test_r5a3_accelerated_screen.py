import numpy as np

from r5a1_screening_candidate_audit import AuditSpec, build_instance, make_engine


def _engine(plant, kwargs, link_state, server_state, accelerated):
    eng = make_engine(
        plant, kwargs, link_state, server_state, candidate_pool=None
    )
    eng.particular_screened_placement = True
    eng.feasibility_corrected_screening = True
    eng.search_policy = "exhaustive_screen"
    eng.max_exhaustive_placements = 5000
    eng.harmonic_shortlist_size = 2
    eng.shortlist_solver_tol = 1e-7
    eng.accelerated_exhaustive_screen = accelerated
    return eng


def _flows(batch):
    return np.vstack([decision.commodity_flow for decision in batch.decisions])


def test_accelerated_screen_matches_legacy_nominal_decision():
    plant, tasks, kwargs, link_state, server_state = build_instance(
        AuditSpec(), 970, "nominal"
    )
    legacy = _engine(
        plant, kwargs, link_state, server_state, accelerated=False
    ).decide_batch(tasks)
    fast = _engine(
        plant, kwargs, link_state, server_state, accelerated=True
    ).decide_batch(tasks)
    assert fast.placement == legacy.placement
    assert abs(fast.objective - legacy.objective) <= 1e-10
    assert np.allclose(_flows(fast), _flows(legacy), atol=1e-10, rtol=1e-10)
    assert fast.capacity_violation <= 2e-6
    assert fast.equality_violation <= 2e-7


def test_accelerated_screen_preserves_feasibility_projection_case():
    plant, tasks, kwargs, link_state, server_state = build_instance(
        AuditSpec(), 951, "very_tight_loaded"
    )
    legacy = _engine(
        plant, kwargs, link_state, server_state, accelerated=False
    ).decide_batch(tasks)
    fast = _engine(
        plant, kwargs, link_state, server_state, accelerated=True
    ).decide_batch(tasks)
    assert fast.placement == legacy.placement
    assert abs(fast.objective - legacy.objective) <= 1e-10
    assert np.allclose(_flows(fast), _flows(legacy), atol=1e-9, rtol=1e-9)
    assert fast.n_routing_solves < legacy.n_routing_solves

from __future__ import annotations

import itertools
import numpy as np

from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine
from r5a1_screening_candidate_audit import AuditSpec, build_instance, make_engine, safe_eval


def test_particular_screen_can_false_reject_harmonic_feasible_placement() -> None:
    spec = AuditSpec()
    plant, tasks, kwargs, link, server = build_instance(spec, 900, "very_tight_loaded")
    eng = make_engine(plant, kwargs, link, server, candidate_pool=None)
    found = False
    for placement in itertools.product(plant.servers, repeat=len(tasks)):
        p = safe_eval(eng, tasks, placement, "particular")
        h = safe_eval(eng, tasks, placement, "harmonic")
        if (not p.feasible) and h.feasible:
            projection = safe_eval(eng, tasks, placement, "feasibility_projection")
            assert projection.feasible
            assert projection.routing.capacity_violation <= 2e-6
            assert projection.routing.equality_violation <= 2e-7
            found = True
            break
    assert found, "registered tight instance must expose the old false-rejection defect"


def test_r5_exhaustive_feasibility_screen_recovers_global_harmonic_placement() -> None:
    spec = AuditSpec()
    plant, tasks, kwargs, link, server = build_instance(spec, 901, "tight")
    landscape_engine = make_engine(plant, kwargs, link, server, candidate_pool=None)
    best_obj = np.inf
    best_place = None
    for placement in itertools.product(plant.servers, repeat=len(tasks)):
        ev = safe_eval(landscape_engine, tasks, placement, "harmonic")
        if ev.feasible and ev.objective < best_obj:
            best_obj = float(ev.objective)
            best_place = tuple(placement)

    eng = make_engine(plant, kwargs, link, server, candidate_pool=None)
    eng.particular_screened_placement = True
    eng.feasibility_corrected_screening = True
    eng.search_policy = "exhaustive_screen"
    eng.max_exhaustive_placements = 5000
    eng.harmonic_shortlist_size = 8
    eng.shortlist_solver_tol = 1e-7
    batch = eng.decide_batch(tasks)

    assert tuple(batch.placement) == best_place
    assert abs(batch.objective - best_obj) / max(abs(best_obj), 1e-12) <= 2e-6
    assert batch.capacity_violation <= 2e-6
    assert batch.equality_violation <= 2e-7

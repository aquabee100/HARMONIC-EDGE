import dataclasses

import pytest

import harmonic_coop.dynamic_offloading as dyn
from tests.test_r6_certified_search import _engine, _instance, _oracle


def _force_failure(eng, target):
    orig_eval = eng._evaluate
    orig_solve = eng._solve_routing
    eng._cur = None

    def ev_wrap(tasks, placement, decision_time, **kw):
        eng._cur = tuple(int(x) for x in placement)
        return orig_eval(tasks, placement, decision_time, **kw)

    def solve_wrap(commodities, cost, **kw):
        sol = orig_solve(commodities, cost, **kw)
        if eng._cur == target:
            sol = dataclasses.replace(sol, success=False, status="forced_failure",
                                      objective=float("inf"))
        return sol

    eng._evaluate = ev_wrap
    eng._solve_routing = solve_wrap
    return eng


def _setup(seed):
    plant, tasks = _instance(seed)
    place, obj, _ = _oracle(_engine(plant), tasks)
    assert place is not None
    return plant, tasks, place, obj


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_fallback_recovers_optimum_after_forced_failure(seed):
    plant, tasks, place, obj = _setup(seed)
    eng = _force_failure(_engine(plant), place)
    res = eng.decide_batch(tasks)
    assert res.placement == place
    assert res.objective == pytest.approx(obj, rel=1e-3)
    assert res.certified_optimal is True


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_unresolved_failure_blocks_optimality_claim(seed, monkeypatch):
    plant, tasks, place, obj = _setup(seed)
    monkeypatch.setattr(dyn, "conic_routing_check",
                        lambda *a, **k: (None, "unresolved", 0.0))
    eng = _force_failure(_engine(plant), place)
    try:
        res = eng.decide_batch(tasks)
    except dyn.UnresolvedBatchError:
        return
    if res.placement != place:
        assert res.certified_optimal is False
        assert res.certified_lower_bound <= obj + 1e-6 * max(1.0, abs(obj))


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_without_fallback_failure_is_treated_as_infeasible(seed):
    plant, tasks, place, obj = _setup(seed)
    eng = _force_failure(_engine(plant), place)
    eng.certified_solver_fallback = False
    try:
        res = eng.decide_batch(tasks)
    except dyn.InfeasibleBatchError:
        return
    assert res.placement != place

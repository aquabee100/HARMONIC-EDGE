from __future__ import annotations

import itertools
import sys
import time
import types
from pathlib import Path

import numpy as np

CORE_ROOT = Path(__file__).resolve().parents[1]
SRC = CORE_ROOT / "source"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
OUTPUT_DIR = CORE_ROOT / "generated_outputs" / "r8"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance
from r6_m3_mechanism_campaign import batch_row, r6_engine
from r6_m2_certified_search_audit import exact_evaluate


def force_full_routing(engine):
    orig = engine._solve_routing

    def wrapped(self, commodities, cost, warm_alpha=None, solver_tol=None, mode_override=None):
        mode = self.solver_mode if mode_override is None else mode_override
        if mode == "harmonic":
            mode = "full_oracle"
        return orig(commodities, cost, warm_alpha=warm_alpha, solver_tol=solver_tol, mode_override=mode)

    engine._solve_routing = types.MethodType(wrapped, engine)
    return engine


def instrument_routing(engine):
    engine._r8_routing_s = 0.0
    engine._r8_routing_calls = 0
    orig = engine._solve_routing

    def wrapped(self, *a, **kw):
        t0 = time.perf_counter()
        out = orig(*a, **kw)
        self._r8_routing_s += time.perf_counter() - t0
        self._r8_routing_calls += 1
        return out

    engine._solve_routing = types.MethodType(wrapped, engine)
    return engine


def exhaustive_search(engine, tasks):
    tasks = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    decision_time = max(t.arrival for t in tasks)
    cache = engine._build_certified_pair_cache(tasks, decision_time)
    best, best_place, n_eval = None, None, 0
    t0 = time.perf_counter()
    for placement in itertools.product(*cache.candidate_lists):
        placement = tuple(int(x) for x in placement)
        ev = exact_evaluate(engine, tasks, placement, decision_time)
        n_eval += 1
        if not ev.feasible:
            continue
        if best is None or ev.objective < best.objective - 1e-8 or (
            abs(ev.objective - best.objective) <= 1e-8 and placement < best_place
        ):
            best, best_place = ev, placement
    return {
        "placement": best_place,
        "objective": float(best.objective) if best is not None else float("inf"),
        "evaluations": n_eval,
        "time_s": time.perf_counter() - t0,
    }


def canonical_objective(plant, kw, ls, ss, tasks, placement):
    eng = r6_engine(plant, kw, ls, ss)
    ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    ev = exact_evaluate(eng, ordered, tuple(int(x) for x in placement), max(t.arrival for t in ordered))
    return float(ev.objective) if ev.feasible else float("inf")


def placement_in_task_order(batch, tasks):
    order = {d.task_id: d.server for d in batch.decisions}
    return tuple(int(order[t.task_id]) for t in sorted(tasks, key=lambda t: (t.arrival, t.task_id)))

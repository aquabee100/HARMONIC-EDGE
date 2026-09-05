from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine
from r4a5_global_placement_surrogate import (
    PLACEMENT_SPECS,
    DirectContext,
    _direct_bounds,
    build_small_instance,
    enumerate_landscape,
    make_engine,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "r4a5"


def _instance(seed: int = 700, regime: str = "nominal"):
    return build_small_instance(PLACEMENT_SPECS[0], seed, regime)


def test_pairwise_option_is_backward_compatible_when_disabled() -> None:
    plant, tasks, kwargs, link, server = _instance()
    implicit = make_engine(plant, kwargs, link, server, pairwise=False).decide_batch(tasks)
    explicit = DynamicHarmonicOffloadingEngine(
        plant, pairwise_refinement=False, max_pairwise_passes=2, **kwargs
    )
    explicit._link_available = link.copy()
    explicit._server_available = server.copy()
    batch = explicit.decide_batch(tasks)
    assert implicit.placement == batch.placement
    assert abs(implicit.objective - batch.objective) <= 1e-8
    assert batch.pairwise_iterations == 0


def test_pairwise_engine_attains_exhaustive_optimum_on_registered_s9_case() -> None:
    plant, tasks, kwargs, link, server = _instance(700, "nominal")
    landscape_engine = make_engine(plant, kwargs, link, server)
    landscape = enumerate_landscape(landscape_engine, tasks)
    global_objective = min(r.objective for r in landscape.values())
    pairwise = make_engine(plant, kwargs, link, server, pairwise=True).decide_batch(tasks)
    assert abs(pairwise.objective - global_objective) / max(abs(global_objective), 1e-12) <= 1e-5


def test_pairwise_trace_is_strictly_monotone() -> None:
    plant, tasks, kwargs, link, server = _instance(701, "tight_loaded")
    batch = make_engine(plant, kwargs, link, server, pairwise=True).decide_batch(tasks)
    trace = np.asarray(batch.monotone_trace, float)
    assert np.all(np.diff(trace) < -1e-9)
    assert batch.pairwise_iterations >= 1


def test_r4a5_all_precommitted_gates_pass() -> None:
    data = json.loads((RESULTS / "r4a5_summary.json").read_text(encoding="utf-8"))
    assert data["all_gates_pass"] is True
    assert all(data["gates"].values())


def test_pairwise_refinement_repairs_registered_coordinate_gap() -> None:
    rows = pd.read_csv(RESULTS / "r4a5_placement_reference.csv")
    assert len(rows) == 100
    assert float((rows.coordinate_relative_gap <= 1e-5).mean()) == 0.51
    assert float((rows.pairwise_relative_gap <= 1e-5).mean()) == 1.0
    assert float(rows.coordinate_relative_gap.max()) > 0.50
    assert float(rows.pairwise_relative_gap.max()) <= 1e-12
    assert np.all(rows.pairwise_relative_gap <= rows.coordinate_relative_gap + 1e-10)


def test_routing_surrogate_has_no_deadline_miss_loss_and_small_score_gap() -> None:
    rows = pd.read_csv(RESULTS / "r4a5_routing_surrogate.csv")
    assert len(rows) == 40
    assert int(rows.miss_reduction.sum()) == 0
    assert int((rows.miss_reduction > 0).sum()) == 0
    assert float(rows.relative_score_gap.quantile(0.95)) <= 0.0025
    assert float(rows.relative_score_gap.max()) <= 0.01
    assert 1000.0 * float(rows.p95_latency_reduction_s.max()) <= 10.0


def test_direct_reference_audit_agrees_and_bounds_contain_convex_solution() -> None:
    rows = pd.read_csv(RESULTS / "r4a5_routing_surrogate.csv")
    audit = rows[rows.de_audit == 1]
    assert len(audit) == 10
    assert float(audit.reference_relative_disagreement.max()) <= 1e-4
    assert float(rows.direct_capacity_violation.max()) <= 2e-6
    assert float(rows.direct_equality_violation.max()) <= 2e-7

    plant, tasks, kwargs, link, server = build_small_instance(PLACEMENT_SPECS[0], 800, "nominal")
    eng = make_engine(plant, kwargs, link, server)
    landscape = enumerate_landscape(eng, tasks)
    placement = min(landscape, key=lambda p: landscape[p].objective)
    ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    ev = eng._evaluate(ordered, placement, max(t.arrival for t in ordered), solver_tol=1e-9)
    ctx = DirectContext.build(eng, ordered, placement)
    bounds = _direct_bounds(ctx)
    alpha = ev.routing.alpha.reshape(-1)
    assert all(lo - 1e-9 <= a <= hi + 1e-9 for a, (lo, hi) in zip(alpha, bounds))

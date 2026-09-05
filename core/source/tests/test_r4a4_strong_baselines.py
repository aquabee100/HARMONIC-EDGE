from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import (
    generic_stacked_nullspace,
    solve_multicommodity_full_reference,
    solve_multicommodity_generic_nullspace,
    solve_multicommodity_harmonic,
    solve_multicommodity_workflow_repair_nullspace,
)
from r4a4_strong_baselines_scaling import ScaleSpec, build_problem


def _small_problem():
    spec = ScaleSpec("TEST", 4, 5, 3, 2, (777,))
    return build_problem(spec, 777)


def test_generic_nullspace_projector_matches_harmonic_space() -> None:
    cx, _commodities, _cost, _capacity, _X_p = _small_problem()
    H = harmonic_basis(cx).H
    N = generic_stacked_nullspace(cx)
    assert H.shape == N.shape
    assert np.linalg.norm(H @ H.T - N @ N.T, ord="fro") < 1e-10


def test_generic_and_harmonic_solvers_match() -> None:
    cx, commodities, cost, capacity, X_p = _small_problem()
    Hs = harmonic_basis(cx)
    N = generic_stacked_nullspace(cx)
    harmonic = solve_multicommodity_harmonic(
        cx, commodities, cost, capacity, harmonic=Hs, X_p=X_p, tol=1e-7
    )
    generic = solve_multicommodity_generic_nullspace(
        cx, commodities, cost, capacity, N=N, X_p=X_p, tol=1e-7
    )
    assert harmonic.success and generic.success
    assert abs(harmonic.objective - generic.objective) <= 1e-10
    assert np.linalg.norm(harmonic.X - generic.X) <= 1e-8


def test_reduced_and_full_space_match_on_small_problem() -> None:
    cx, commodities, cost, capacity, X_p = _small_problem()
    reduced = solve_multicommodity_harmonic(
        cx, commodities, cost, capacity, harmonic=harmonic_basis(cx), X_p=X_p, tol=1e-7
    )
    full = solve_multicommodity_full_reference(
        cx, commodities, cost, capacity, X0=X_p, tol=1e-7, max_iter=500
    )
    assert reduced.success and full.success
    rel = abs(reduced.objective - full.objective) / max(abs(full.objective), 1e-12)
    assert rel <= 1e-6
    assert reduced.equality_violation <= 1e-7
    assert full.equality_violation <= 1e-6


def test_closed_form_workflow_repair_is_feasible_and_minimum_deviation() -> None:
    cx, commodities, cost, capacity, X_p = _small_problem()
    rng = np.random.default_rng(123)
    X_graph = X_p + rng.normal(scale=0.1, size=X_p.shape)
    repair = solve_multicommodity_workflow_repair_nullspace(
        cx,
        commodities,
        cost,
        capacity * 10.0,
        X_graph,
        secondary_cost_weight=0.0,
        X_p=X_p,
    )
    assert repair.success
    assert repair.equality_violation <= 1e-8
    assert repair.capacity_violation <= 1e-8
    assert np.linalg.norm(repair.X - X_graph) <= np.linalg.norm(X_p - X_graph) + 1e-10


def test_r4a4_registered_gates_pass() -> None:
    path = Path(__file__).resolve().parents[1] / "results" / "r4a4" / "r4a4_analysis.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["all_gates_pass"] is True
    assert all(data["gates"].values())


def test_r4a4_full_space_exactness_and_large_reduced_case_are_present() -> None:
    path = Path(__file__).resolve().parents[1] / "results" / "r4a4" / "r4a4_analysis.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["max_reduced_full_relative_gap"] <= 1e-5
    assert data["scaling_summary"]["G225"]["n_edges"] == 420
    assert data["scaling_summary"]["G225"]["dimension_ratio"] < 0.03


def test_r4a4_graph_relaxation_and_feasible_controls_are_distinguished() -> None:
    path = Path(__file__).resolve().parents[1] / "results" / "r4a4" / "r4a4_analysis.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["graph_cec_run_violation_fraction"] == 1.0
    assert data["min_repair_minus_direct_workflow_cec_routing_objective"] >= -1e-7

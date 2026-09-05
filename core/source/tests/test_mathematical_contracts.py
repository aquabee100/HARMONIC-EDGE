from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import nnls

import harmonic_coop as hc
from stage3_configs import build_stage3_plant, engine_kwargs, generate_stage3_tasks


def _stacked(cx):
    return cx.B1 if cx.n_faces == 0 else np.vstack([cx.B1, cx.B2.T])


def test_chain_complex_harmonic_rank_identity():
    for rows, cols, fill in [(3, 4, 0.0), (3, 4, 0.5), (4, 4, 1.0)]:
        cx = hc.grid_2d_complex(rows, cols, fill_fraction=fill, seed=7)
        assert cx.check_chain_complex() == 0.0
        A = _stacked(cx)
        rank = np.linalg.matrix_rank(A, tol=1e-9)
        H = hc.harmonic_basis(cx, tol=1e-9)
        assert H.beta_1 == cx.n_edges - rank
        assert_allclose(A @ H.H, 0.0, atol=1e-10)
        assert_allclose(H.H.T @ H.H, np.eye(H.beta_1), atol=1e-10)


def test_consistent_workflow_target_and_affine_feasible_set():
    cx = hc.grid_2d_complex(3, 4, fill_fraction=0.5, seed=3)
    H = hc.harmonic_basis(cx)
    _, c = hc.workflow_curl_signal(cx, face_id=0, magnitude=0.17)
    com = hc.commodity_from_source_sink(
        cx, source=0, sink=11, volume=0.8,
        workflow_face=0, workflow_magnitude=0.17,
    )
    x_p = hc.particular_flow(cx, com.b, com.c)
    assert_allclose(cx.B1 @ x_p, com.b, atol=1e-10)
    assert_allclose(cx.B2.T @ x_p, c, atol=1e-10)

    assert_allclose(H.H.T @ x_p, 0.0, atol=1e-10)

    rng = np.random.default_rng(14)
    alpha = rng.normal(size=H.beta_1)
    x = x_p + H.H @ alpha
    assert_allclose(cx.B1 @ x, com.b, atol=1e-10)
    assert_allclose(cx.B2.T @ x, com.c, atol=1e-10)


def test_smoothing_is_uniform_and_capacity_conservative():
    rng = np.random.default_rng(19)
    X = rng.normal(size=(3, 17))
    eps = 1e-5
    exact = np.sum(np.abs(X), axis=0)
    smooth = np.sum(np.sqrt(X * X + eps * eps), axis=0)
    delta = smooth - exact
    assert np.all(delta >= -1e-15)
    assert np.all(delta <= X.shape[0] * eps + 1e-15)
    cap = smooth + 0.1
    assert np.all(exact <= cap)


def test_multicommodity_gradient_matches_finite_difference():
    rng = np.random.default_rng(23)
    K, m = 3, 11
    X = rng.normal(size=(K, m))
    cost = hc.MultiCommodityCost(
        q=rng.uniform(0.2, 2.0, size=m),
        d=rng.uniform(0.0, 1.0, size=m),
        smooth_eps=1e-5,
        commodity_ridge=1e-8,
    )
    G = cost.gradient_x(X)
    h = 1e-6
    for k, e in [(0, 0), (1, 4), (2, 10)]:
        E = np.zeros_like(X)
        E[k, e] = 1.0
        fd = (cost.value(X + h * E) - cost.value(X - h * E)) / (2 * h)
        assert abs(fd - G[k, e]) <= 2e-6 * max(1.0, abs(fd), abs(G[k, e]))


def test_reduced_and_full_formulations_match_on_representative_seeds():
    gaps = []
    for seed in range(3):
        plant, hot = build_stage3_plant("N30", seed)
        tasks = generate_stage3_tasks(plant, hot, "N30", 1.2, "high", seed)[:2]
        eng = hc.DynamicHarmonicOffloadingEngine(
            plant, solver_mode="harmonic", **engine_kwargs()
        )
        t = max(task.arrival for task in tasks)
        placement = eng._initial_placement(tasks, t)
        commodities = eng._commodities(tasks, placement)
        cost = eng._routing_cost(t, tasks, placement)
        cap = eng._batch_capacity()
        Xp = hc.particular_flows(plant.cx, commodities)
        reduced = hc.solve_multicommodity_harmonic(
            plant.cx, commodities, cost, cap,
            harmonic=eng._harmonic, X_p=Xp,
        )
        full = hc.solve_multicommodity_full_reference(
            plant.cx, commodities, cost, cap, X0=Xp, max_iter=800,
        )
        comparison = hc.compare_reduced_to_reference(reduced, full)
        assert comparison["both_success"]
        gaps.append(comparison["relative_objective_gap"])
    assert max(gaps) < 1e-6


def test_beta_zero_collapse_is_exact():
    cx = hc.grid_2d_complex(3, 3, fill_fraction=1.0, seed=0)
    H = hc.harmonic_basis(cx)
    assert H.beta_1 == 0
    coms = [
        hc.commodity_from_source_sink(
            cx, 0, 8, 0.25, workflow_face=0, workflow_magnitude=0.02
        )
    ]
    cost = hc.MultiCommodityCost(np.ones(cx.n_edges), np.zeros(cx.n_edges))
    Xp = hc.particular_flows(cx, coms)
    sol = hc.solve_multicommodity_harmonic(
        cx, coms, cost, np.full(cx.n_edges, 5.0), harmonic=H, X_p=Xp
    )
    assert sol.success
    assert_allclose(sol.X, Xp, atol=1e-12)
    assert sol.reduced_dimension == 0


def test_active_capacity_kkt_certificate():


    cx = hc.ring_complex(4, n_faces=0)
    coms = [hc.commodity_from_source_sink(cx, 0, 2, 1.0)]
    cost = hc.MultiCommodityCost(
        q=np.ones(4) * 0.1,
        d=np.array([0.0, 0.0, 4.0, 4.0]),
        smooth_eps=1e-6,
        commodity_ridge=1e-8,
    )
    cap = np.ones(4) * 0.75
    H = hc.harmonic_basis(cx)
    Xp = hc.particular_flows(cx, coms)
    sol = hc.solve_multicommodity_harmonic(
        cx, coms, cost, cap, harmonic=H, X_p=Xp, max_iter=1000, tol=1e-10
    )
    assert sol.success

    X = sol.X
    grad = (cost.gradient_x(X) @ H.H).reshape(-1)
    slack = cap - cost.load(X)
    sabs = np.sqrt(X * X + cost.smooth_eps**2)
    ratio = X / sabs
    Jg = np.empty((cx.n_edges, H.beta_1))
    Jg[:, :] = -(ratio[0, :, None] * H.H)
    active = np.where(slack < 1e-5)[0]
    multipliers, _ = nnls(Jg[active].T, grad)
    stationarity = np.linalg.norm(grad - Jg[active].T @ multipliers)
    complementarity = np.max(np.abs(multipliers * slack[active]))
    assert stationarity < 1e-8
    assert complementarity < 1e-8
    assert np.all(multipliers >= 0)


def test_routing_delay_alignment_with_declared_smoothing_bound():
    plant, hot = build_stage3_plant("N30", 1)
    tasks = generate_stage3_tasks(plant, hot, "N30", 1.2, "high", 1)[:3]
    eng = hc.DynamicHarmonicOffloadingEngine(
        plant, solver_mode="harmonic", **engine_kwargs()
    )
    t = max(task.arrival for task in tasks)
    placement = eng._initial_placement(tasks, t)
    ev = eng._evaluate(tasks, placement, t)

    volumes = np.asarray([eng._task_volume(task) for task in tasks])
    measured = float(np.dot(volumes, ev.network_delay))
    backlog = np.maximum(eng.link_available - t, 0.0)
    cap = np.maximum(plant.link_capacity, 1e-9)
    smooth_load = ev.routing.load
    exact_load = np.sum(np.abs(ev.routing.X), axis=0)
    smooth_delay_component = float(
        np.sum(backlog * smooth_load + smooth_load * smooth_load / cap)
    )
    gap = smooth_delay_component - measured
    bound = float(
        np.sum((smooth_load - exact_load) * (backlog + smooth_load / cap))
    ) + 1e-12
    assert gap >= -1e-8
    assert gap <= bound + 1e-8

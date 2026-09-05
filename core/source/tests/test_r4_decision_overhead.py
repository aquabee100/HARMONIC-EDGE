from __future__ import annotations

import numpy as np

from harmonic_coop import DynamicHarmonicOffloadingEngine, harmonic_basis, summarise_dynamic_run
from harmonic_coop.feasible_flow import ParticularFlowOperator, particular_flow
from stage3_configs import build_stage3_plant, engine_kwargs, generate_stage3_tasks


def test_reusable_particular_operator_matches_lstsq() -> None:
    plant, hotspots = build_stage3_plant("N30", seed=2)
    tasks = generate_stage3_tasks(plant, hotspots, "N30", 1.2, "high", seed=2)
    eng = DynamicHarmonicOffloadingEngine(
        plant,
        solver_mode="particular",
        precomputed_harmonic=harmonic_basis(plant.cx),
        **engine_kwargs(),
    )
    placement = eng._initial_placement(tasks[:3], max(t.arrival for t in tasks[:3]))
    commodities = eng._commodities(tasks[:3], placement)
    op = ParticularFlowOperator.from_complex(plant.cx)
    bs = np.vstack([c.b for c in commodities])
    cs = np.vstack([c.c for c in commodities])
    fast = op.solve_many(bs, cs)
    reference = np.vstack([particular_flow(plant.cx, c.b, c.c) for c in commodities])
    assert np.allclose(fast, reference, atol=2e-12, rtol=2e-12)


def test_wall_clock_mode_applies_batch_decision_barrier() -> None:
    plant, hotspots = build_stage3_plant("N30", seed=0)
    tasks = generate_stage3_tasks(plant, hotspots, "N30", 1.2, "high", seed=0)[:3]
    H = harmonic_basis(plant.cx)
    kwargs = dict(engine_kwargs())

    exec_engine = DynamicHarmonicOffloadingEngine(
        plant,
        solver_mode="harmonic",
        precomputed_harmonic=H,
        timeline_mode="execution_only",
        decision_overhead_override_s=0.05,
        **kwargs,
    )
    wall_engine = DynamicHarmonicOffloadingEngine(
        plant,
        solver_mode="harmonic",
        precomputed_harmonic=H,
        timeline_mode="wall_clock",
        decision_overhead_override_s=0.05,
        **kwargs,
    )
    b_exec = exec_engine.decide_batch(tasks)
    b_wall = wall_engine.decide_batch(tasks)

    assert b_exec.placement == b_wall.placement
    assert np.allclose(
        np.vstack([d.commodity_flow for d in b_exec.decisions]),
        np.vstack([d.commodity_flow for d in b_wall.decisions]),
        atol=2e-7,
        rtol=2e-7,
    )
    for d_exec, d_wall in zip(b_exec.decisions, b_wall.decisions):
        assert np.isclose(d_wall.wall_latency - d_wall.execution_latency, 0.05, atol=2e-6)
        assert np.isclose(d_wall.latency, d_wall.wall_latency, atol=1e-12)
        assert np.isclose(d_exec.latency, d_exec.execution_latency, atol=1e-12)
    assert np.isclose(b_wall.applied_decision_overhead_s, 0.05)
    assert np.isclose(b_wall.decision_ready_time - b_wall.decision_start_time, 0.05)

    metrics = summarise_dynamic_run([b_wall], plant)
    assert metrics.wall_p95_latency > metrics.execution_p95_latency
    assert metrics.mean_decision_overhead_per_task_ms > 0.0


def test_search_refinement_preserves_strict_final_feasibility() -> None:
    plant, hotspots = build_stage3_plant("N60", seed=1)
    tasks = generate_stage3_tasks(plant, hotspots, "N60", 1.2, "high", seed=1)[:3]
    engine = DynamicHarmonicOffloadingEngine(
        plant,
        solver_mode="harmonic",
        precomputed_harmonic=harmonic_basis(plant.cx),
        search_solver_tol=1e-3,
        final_solver_tol=1e-5,
        **engine_kwargs(),
    )
    batch = engine.decide_batch(tasks)
    assert batch.capacity_violation <= 2e-6
    assert batch.equality_violation <= 2e-7
    assert batch.n_routing_solves >= 2
    assert batch.routing_solve_time_s <= batch.decision_time_s + 1e-9

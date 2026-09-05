import numpy as np

from harmonic_coop import harmonic_basis
from harmonic_coop.published_baselines_r7 import (
    CLASSICAL_METHODS_R7,
    DISTINCT_MAIN_METHODS_R7,
    WorkflowConstrainedPublishedEngineR7,
)
from harmonic_coop.final_policy import FINAL_SOLVER_TOL, R5A8_TAIL_LATENCY_WEIGHT
from stage3_configs import build_stage3_plant, generate_stage3_tasks, engine_kwargs


def _run(mode: str, seed: int = 5100):
    plant, hot = build_stage3_plant("N30", seed)
    tasks = generate_stage3_tasks(plant, hot, "N30", 1.2, "high", seed)
    H = harmonic_basis(plant.cx)
    kw = dict(engine_kwargs())
    kw.update({
        "timeline_mode": "execution_only",
        "split_infeasible_batches": True,
        "invariant_edge_tol": 1e-10,
        "final_solver_tol": FINAL_SOLVER_TOL,
        "tail_latency_weight": R5A8_TAIL_LATENCY_WEIGHT,
    })
    eng = WorkflowConstrainedPublishedEngineR7(
        plant,
        published_mode=mode,
        solver_mode="harmonic",
        rng_seed=seed,
        precomputed_harmonic=H,
        adaptation_coordinate_passes=0,
        **kw,
    )
    return plant, eng.run(tasks)


def test_r7_reports_ten_distinct_main_baseline_names():
    assert len(CLASSICAL_METHODS_R7) == 4
    assert len(DISTINCT_MAIN_METHODS_R7) == 10
    assert len(set(DISTINCT_MAIN_METHODS_R7)) == 10


def test_classical_registered_baselines_return_complete_feasible_runs():
    for mode in CLASSICAL_METHODS_R7:
        plant, batches = _run(mode)
        assert sum(len(b.decisions) for b in batches) == 18
        assert all(all(s in plant.servers for s in b.placement) for b in batches)
        assert max((d.workflow_violation for b in batches for d in b.decisions), default=0.0) < 1e-10
        assert max((b.capacity_violation for b in batches), default=0.0) <= 1e-10


def test_classical_modes_are_not_all_the_same_policy():
    placements = {}
    for mode in CLASSICAL_METHODS_R7:
        sig = []
        for seed in (5100, 5101):
            _, batches = _run(mode, seed)
            sig.extend(tuple(b.placement) for b in batches)
        placements[mode] = tuple(sig)
    assert len(set(placements.values())) == len(CLASSICAL_METHODS_R7)


def test_classical_baselines_are_deterministic():
    for mode in CLASSICAL_METHODS_R7:
        _, a = _run(mode, 5101)
        _, b = _run(mode, 5101)
        pa = [tuple(x.placement) for x in a]
        pb = [tuple(x.placement) for x in b]
        assert pa == pb

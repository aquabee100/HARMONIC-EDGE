from __future__ import annotations

import numpy as np
import pytest

from harmonic_coop import DynamicHarmonicOffloadingEngine, harmonic_basis, summarise_dynamic_run
from harmonic_coop.dynamic_offloading import InfeasibleBatchError
from harmonic_coop.final_policy import r5_final_policy_kwargs
from stage5b_configs import build_scenario_plant, generate_robust_tasks, engine_kwargs


def _engine(method: str, split: bool):
    plant, hot, _ = build_scenario_plant('N60', 'irregular_unseen', 1106)
    tasks = generate_robust_tasks(plant, hot, 'N60', 'irregular_unseen', 1106)
    kw = dict(engine_kwargs())
    kw.update(r5_final_policy_kwargs(method, timeline_mode='wall_clock'))
    kw['split_infeasible_batches'] = split
    eng = DynamicHarmonicOffloadingEngine(
        plant, solver_mode=method, rng_seed=1106,
        precomputed_harmonic=harmonic_basis(plant.cx), **kw,
    )
    return plant, tasks, eng


def test_invariant_edge_certificate_exposes_unrepairable_parent_batch():
    plant, tasks, eng = _engine('harmonic', split=False)
    for i in range(3):
        eng.decide_batch(tasks[3*i:3*(i+1)])
    with pytest.raises(InfeasibleBatchError):
        eng.decide_batch(tasks[9:12])


def test_recursive_batch_split_preserves_all_tasks_and_feasibility():
    for method in ('particular', 'harmonic'):
        plant, tasks, eng = _engine(method, split=True)
        batches = eng.run(tasks)
        metrics = summarise_dynamic_run(batches, plant)
        assert metrics.n_tasks == len(tasks)
        assert len(batches) == 7
        assert [len(b.task_ids) for b in batches][3:5] == [2, 1]
        assert max(b.split_depth for b in batches) == 1
        assert metrics.capacity_violations == 0
        assert metrics.workflow_violations == 0
        assert max(b.equality_violation for b in batches) < 1e-8

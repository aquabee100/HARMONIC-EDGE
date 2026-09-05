"""Reproducible v2 scientific gates and matched pilot evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .cell_complex import grid_2d_complex
from .dynamic_offloading import DynamicHarmonicOffloadingEngine, summarise_dynamic_run
from .hodge import betti_1, harmonic_basis
from .multicommodity import (
    MultiCommodityCost,
    commodity_from_source_sink,
    compare_reduced_to_reference,
    particular_flows,
    solve_multicommodity_full_reference,
    solve_multicommodity_harmonic,
)
from .scenario import build_plant, generate_task_stream


@dataclass
class V2GateReport:
    exactness_max_relative_gap: float
    max_capacity_violation: float
    max_equality_violation: float
    beta_zero_collapse_error: float
    fair_runtime_speedup: float
    harmonic_mean_failure: float
    particular_mean_failure: float
    harmonic_mean_p95: float
    particular_mean_p95: float
    n_pilot_seeds: int

    @property
    def correctness_passed(self) -> bool:
        return (
            self.exactness_max_relative_gap < 5e-5
            and self.max_capacity_violation < 3e-6
            and self.max_equality_violation < 3e-6
            and self.beta_zero_collapse_error < 1e-10
        )

    def as_dict(self) -> dict:
        out = asdict(self)
        out["correctness_passed"] = self.correctness_passed
        return out


def _small_problem(seed: int):
    plant = build_plant(
        n_servers=4, n_gateways=2, n_workflows=2, workflow_len=4, seed=seed
    )
    cx = plant.cx
    coms = [
        commodity_from_source_sink(
            cx, 0, plant.servers[0], 0.35 + 0.02 * seed,
            workflow_face=0, workflow_magnitude=0.04,
        ),
        commodity_from_source_sink(
            cx, 1, plant.servers[1], 0.45 + 0.01 * seed,
            workflow_face=1, workflow_magnitude=0.05,
        ),
    ]
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.1, 0.5, cx.n_edges)
    d = rng.uniform(0.01, 0.08, cx.n_edges)
    cost = MultiCommodityCost(q=q, d=d, smooth_eps=1e-5)
    cap = np.full(cx.n_edges, 2.0)
    return plant, coms, cost, cap


def run_v2_gates(
    exactness_seeds: tuple[int, ...] = (0, 1, 2),
    pilot_seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> V2GateReport:
    gaps = []
    caps = []
    eqs = []
    speedups = []

    for seed in exactness_seeds:
        plant, coms, cost, cap = _small_problem(seed)
        cx = plant.cx


        Hs = harmonic_basis(cx)
        t0 = perf_counter()
        red = solve_multicommodity_harmonic(cx, coms, cost, cap, harmonic=Hs)
        t_red = perf_counter() - t0

        t0 = perf_counter()
        full = solve_multicommodity_full_reference(cx, coms, cost, cap)
        t_full = perf_counter() - t0

        cmp = compare_reduced_to_reference(red, full)
        if not cmp["both_success"]:
            raise RuntimeError(f"v2 exactness problem failed at seed {seed}: {cmp}")
        gaps.append(float(cmp["relative_objective_gap"]))
        caps.extend([red.capacity_violation, full.capacity_violation])
        eqs.extend([red.equality_violation, full.equality_violation])
        speedups.append(t_full / max(t_red, 1e-12))


    cx0 = grid_2d_complex(3, 3, fill_fraction=1.0, seed=0)
    assert betti_1(cx0) == 0
    coms0 = [commodity_from_source_sink(cx0, 0, 8, 0.2, 0, 0.01)]
    cost0 = MultiCommodityCost(
        q=np.ones(cx0.n_edges) * 0.2,
        d=np.ones(cx0.n_edges) * 0.02,
        smooth_eps=1e-5,
    )
    Xp0 = particular_flows(cx0, coms0)
    sol0 = solve_multicommodity_harmonic(
        cx0, coms0, cost0, np.full(cx0.n_edges, 4.0)
    )
    collapse = float(np.linalg.norm(sol0.X - Xp0))

    h_fail, p_fail, h_p95, p_p95 = [], [], [], []
    for seed in pilot_seeds:
        plant = build_plant(
            n_servers=6, n_gateways=3, n_workflows=3,
            workflow_len=4, connectivity=0.28, seed=100 + seed,
        )
        tasks = generate_task_stream(
            plant, n_tasks=12, horizon=20.0, load_scale=0.4,
            deadline_slack=8.0, seed=200 + seed,
        )
        common = dict(
            batch_size=3,
            routing_window=2.0,
            candidate_pool=None,
            max_coordinate_passes=2,
            control_fraction=0.15,
        )
        harm = DynamicHarmonicOffloadingEngine(
            plant, solver_mode="harmonic", **common
        )
        part = DynamicHarmonicOffloadingEngine(
            plant, solver_mode="particular", **common
        )
        mh = summarise_dynamic_run(harm.run(tasks), plant)
        mp = summarise_dynamic_run(part.run(tasks), plant)
        h_fail.append(mh.deadline_miss_rate)
        p_fail.append(mp.deadline_miss_rate)
        h_p95.append(mh.p95_latency)
        p_p95.append(mp.p95_latency)

    return V2GateReport(
        exactness_max_relative_gap=float(max(gaps)),
        max_capacity_violation=float(max(caps)),
        max_equality_violation=float(max(eqs)),
        beta_zero_collapse_error=collapse,
        fair_runtime_speedup=float(np.median(speedups)),
        harmonic_mean_failure=float(np.mean(h_fail)),
        particular_mean_failure=float(np.mean(p_fail)),
        harmonic_mean_p95=float(np.mean(h_p95)),
        particular_mean_p95=float(np.mean(p_p95)),
        n_pilot_seeds=len(pilot_seeds),
    )

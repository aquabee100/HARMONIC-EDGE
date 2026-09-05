"""
metrics.py
==========

Evaluation metrics for HARMONIC-COOP, matching the proposal's list:

  * total task-completion cost
  * deadline-miss rate
  * p95 / p99 completion latency
  * maximum link utilisation
  * communication energy
  * objective gap to the exact optimiser
  * online decision time
  * optimisation dimension beta_1 / |E|
  * harmonic cost reduction
  * workflow-feasibility violations

Plus the key *explanatory* variable

  * harmonic optimisation opportunity   zeta_H = || H^T grad J_net(x_p) ||_2

which measures whether moving in the harmonic coordinates can reduce the
current cost at all (zeta_H = 0 => nothing to gain, regardless of beta_1).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np

from .cell_complex import CellComplex
from .cost_model import QuadraticCost
from .hodge import HarmonicSpace





def harmonic_opportunity(
    cost: QuadraticCost,
    H: np.ndarray,
    x_p: np.ndarray,
) -> float:
    """zeta_H = || H^T grad J(x_p) ||_2 -- projected-gradient magnitude."""
    if H.shape[1] == 0:
        return 0.0
    g = cost.gradient(x_p)
    return float(np.linalg.norm(H.T @ g))





def max_link_utilisation(x: np.ndarray, capacity: np.ndarray) -> float:
    """max_e |x_e| / C_e."""
    return float(np.max(np.abs(x) / np.maximum(capacity, 1e-9)))


def communication_energy(x: np.ndarray, energy_per_unit: np.ndarray | None = None) -> float:
    """Sum of |x_e| weighted by per-edge transmission energy."""
    if energy_per_unit is None:
        energy_per_unit = np.ones_like(x)
    return float(np.sum(energy_per_unit * np.abs(x)))


def feasibility_violation(
    cx: CellComplex,
    x: np.ndarray,
    b: np.ndarray,
    c: np.ndarray | None = None,
) -> float:
    """||B1 x - b|| + ||B2^T x - c||  -- total constraint violation."""
    v = float(np.linalg.norm(cx.B1 @ x - np.asarray(b, float).reshape(-1)))
    if cx.n_faces > 0:
        cc = np.zeros(cx.n_faces) if c is None else np.asarray(c, float).reshape(-1)
        v += float(np.linalg.norm(cx.B2.T @ x - cc))
    return v





@dataclass
class RunMetrics:
    n_tasks: int
    total_objective: float
    total_network_cost: float
    deadline_miss_rate: float
    p50_latency: float
    p95_latency: float
    p99_latency: float
    max_link_utilisation: float
    communication_energy: float
    mean_solve_dimension: float
    dimension_ratio: float
    beta_1: int
    n_edges: int

    def as_dict(self) -> dict:
        return asdict(self)


def summarise_decisions(
    decisions: Sequence,
    plant,
    tasks: Sequence,
) -> RunMetrics:
    """Aggregate a stream of :class:`~harmonic_coop.offloading.Decision`."""
    cx = plant.cx
    n = len(decisions)

    latencies = []
    net_costs = []
    obj = 0.0
    misses = 0
    max_util = 0.0
    energy = 0.0
    dims = []

    for dec, task in zip(decisions, tasks):
        obj += dec.marginal_objective
        net_costs.append(dec.network_cost)

        lat = getattr(dec, "estimated_latency", dec.allocation.compute_delay)
        latencies.append(float(lat))
        if not dec.met_deadline:
            misses += 1
        max_util = max(max_util, max_link_utilisation(dec.x, plant.link_capacity))
        energy += communication_energy(dec.x)
        dims.append(dec.solve_dimension)

    lat = np.asarray(latencies) if latencies else np.zeros(1)
    return RunMetrics(
        n_tasks=n,
        total_objective=float(obj),
        total_network_cost=float(np.sum(net_costs)),
        deadline_miss_rate=misses / max(n, 1),
        p50_latency=float(np.percentile(lat, 50)),
        p95_latency=float(np.percentile(lat, 95)),
        p99_latency=float(np.percentile(lat, 99)),
        max_link_utilisation=max_util,
        communication_energy=energy,
        mean_solve_dimension=float(np.mean(dims)) if dims else 0.0,
        dimension_ratio=float(np.mean(dims)) / max(cx.n_edges, 1) if dims else 0.0,
        beta_1=decisions[0].beta_1 if decisions else 0,
        n_edges=cx.n_edges,
    )





def objective_gap(harmonic_cost: float, oracle_cost: float) -> float:
    """Relative gap |J_harmonic - J_oracle| / max(|J_oracle|, eps)."""
    return abs(harmonic_cost - oracle_cost) / max(abs(oracle_cost), 1e-12)

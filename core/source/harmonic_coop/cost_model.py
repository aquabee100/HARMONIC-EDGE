"""
cost_model.py
=============

Convex communication-cost models for cooperative offloading.

The network objective aggregates per-edge transmission costs

        J_net(x) = sum_e  phi_e(x_e)

with phi_e convex, capturing communication delay, bandwidth occupancy,
congestion, transmission energy and a reliability penalty. HARMONIC-COOP's
closed-form machinery targets the quadratic instance

        phi_e(x_e) = 1/2 q_e x_e^2 + d_e x_e ,

i.e. J_net(x) = 1/2 x^T Q x + d^T x with Q = diag(q). A diagonal Q already
models per-link congestion (quadratic queueing-like penalty) and heterogeneous
link quality; an optional coupling term adds shared-medium interference
between edges that touch the same node.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cell_complex import CellComplex


@dataclass
class QuadraticCost:
    """J(x) = 1/2 x^T Q x + d^T x with SPD Q."""

    Q: np.ndarray
    d: np.ndarray

    def value(self, x: np.ndarray) -> float:
        return float(0.5 * x @ self.Q @ x + self.d @ x)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return self.Q @ x + self.d


def congestion_cost(
    cx: CellComplex,
    link_quality: np.ndarray | None = None,
    energy_bias: np.ndarray | None = None,
    interference: float = 0.0,
    ridge: float = 1e-6,
    seed: int | None = None,
) -> QuadraticCost:
    """Build a quadratic communication cost for a cell complex.

    Parameters
    ----------
    link_quality:
        Per-edge quadratic coefficient ``q_e >= 0`` (higher = more congestion-
        sensitive / worse link). Randomised if ``None``.
    energy_bias:
        Per-edge linear coefficient ``d_e`` (directional transmission-energy or
        reliability bias). Randomised small if ``None``.
    interference:
        If > 0, adds shared-medium coupling: edges sharing a node contribute an
        off-diagonal penalty scaled by this value. Keeps Q SPD via ``ridge``.
    ridge:
        Tikhonov term added to the diagonal to guarantee ``Q >> 0``.
    """
    rng = np.random.default_rng(seed)
    m = cx.n_edges

    if link_quality is None:
        link_quality = rng.uniform(0.5, 2.0, size=m)
    q = np.asarray(link_quality, float).reshape(-1)

    if energy_bias is None:
        energy_bias = rng.uniform(-0.2, 0.2, size=m)
    d = np.asarray(energy_bias, float).reshape(-1)

    Q = np.diag(q)

    if interference > 0:

        node_edges: dict[int, list[int]] = {v: [] for v in range(cx.n_nodes)}
        for k, (i, j) in enumerate(cx.edges):
            node_edges[i].append(k)
            node_edges[j].append(k)
        for edges in node_edges.values():
            for a in edges:
                for bnd in edges:
                    if a != bnd:
                        Q[a, bnd] += interference

        Q = 0.5 * (Q + Q.T)

    Q = Q + ridge * np.eye(m)

    min_eig = np.linalg.eigvalsh(Q).min()
    if min_eig <= 0:
        Q = Q + (abs(min_eig) + ridge) * np.eye(m)

    return QuadraticCost(Q=Q, d=d)


def capacity_vector(
    cx: CellComplex,
    base: float = 5.0,
    spread: float = 0.5,
    seed: int | None = None,
) -> np.ndarray:
    """Random-but-reproducible per-edge capacity ``C_e > 0``."""
    rng = np.random.default_rng(seed)
    return base * (1.0 + spread * rng.uniform(-1.0, 1.0, size=cx.n_edges))

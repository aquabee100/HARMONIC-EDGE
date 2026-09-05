"""
harmonic_solver.py
==================

Betti-reduced harmonic cooperative offloading -- the core optimiser.

Fundamental parameterisation theorem
------------------------------------

Let ``x_p`` be any flow with ``B1 x_p = b`` and ``B2^T x_p = c``, and let the
columns of ``H`` be an orthonormal basis of ``ker(L1)``. Then **every** flow
satisfying the same requirements is

        x = x_p + H alpha ,     alpha in R^{beta_1} .                       (*)

Proof. If ``B1 x = b`` and ``B2^T x = c`` then ``z = x - x_p`` obeys
``B1 z = 0`` and ``B2^T z = 0``, so ``z in ker(B1) ∩ ker(B2^T) = ker(L1)``.
Hence ``z = H alpha`` for some ``alpha``.  ∎

Because ``B1 H = 0`` and ``B2^T H = 0``, *any* choice of ``alpha`` keeps the
flow feasible -- no repair / projection back onto the constraints is ever
needed. HARMONIC-COOP therefore optimises the ``beta_1`` coordinates
``alpha`` instead of the ``|E|`` edge flows ``x``.

Quadratic network cost -> closed form
-------------------------------------

For ``J(x) = 1/2 x^T Q x + d^T x`` with ``Q >> 0`` define

        Q_H = H^T Q H ,     g_H = H^T (Q x_p + d) .

The unconstrained optimum and exact cost reduction are

        alpha* = - Q_H^{-1} g_H ,     x* = x_p + H alpha* ,
        J(x_p) - J(x*) = 1/2 g_H^T Q_H^{-1} g_H  >= 0 .

So the algorithm can never *increase* the convex objective, and improves it
strictly whenever ``g_H != 0``.

General convex cost / capacity limits -> small QP
-------------------------------------------------

With per-edge capacities ``-C_e <= x_e <= C_e`` (or a general convex separable
``sum_e phi_e(x_e)``) the reduced problem is a convex program in the tiny
variable ``alpha in R^{beta_1}``. We solve it with cvxpy when available and
fall back to projected gradient otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .cell_complex import CellComplex
from .hodge import HarmonicSpace, harmonic_basis
from .feasible_flow import particular_flow

try:
    import cvxpy as cp

    _HAVE_CVXPY = True
except Exception:
    _HAVE_CVXPY = False





@dataclass
class HarmonicSolution:
    alpha: np.ndarray
    x: np.ndarray
    x_p: np.ndarray
    cost: float
    cost_particular: float
    cost_reduction: float
    beta_1: int
    n_edges: int
    feasible: bool
    method: str

    @property
    def dimension_ratio(self) -> float:
        return self.beta_1 / max(self.n_edges, 1)





def solve_quadratic_closed_form(
    H: np.ndarray,
    x_p: np.ndarray,
    Q: np.ndarray,
    d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(alpha_star, x_star, cost_reduction)`` for the quadratic cost.

    Solves ``alpha* = -Q_H^{-1} g_H`` via a symmetric positive-definite solve
    (no explicit inverse).
    """
    beta_1 = H.shape[1]
    if beta_1 == 0:
        return np.zeros(0), x_p.copy(), 0.0

    Q_H = H.T @ Q @ H
    g_H = H.T @ (Q @ x_p + d)


    try:
        from scipy.linalg import cho_factor, cho_solve

        c_and_lower = cho_factor(Q_H)
        alpha = -cho_solve(c_and_lower, g_H)
    except Exception:
        alpha = -np.linalg.solve(Q_H, g_H)

    x_star = x_p + H @ alpha
    reduction = 0.5 * float(g_H @ (-alpha))
    return alpha, x_star, reduction





def solve_quadratic_capacity(
    H: np.ndarray,
    x_p: np.ndarray,
    Q: np.ndarray,
    d: np.ndarray,
    capacity: np.ndarray,
    max_iter: int = 500,
    step: float | None = None,
) -> np.ndarray:
    """Minimise the quadratic cost over ``alpha`` with box limits on ``x``.

    Constraints: ``-capacity <= x_p + H alpha <= capacity`` (elementwise).
    Uses cvxpy if present, else projected-gradient descent in alpha-space.
    """
    beta_1 = H.shape[1]
    if beta_1 == 0:
        return np.zeros(0)

    if _HAVE_CVXPY:
        alpha = cp.Variable(beta_1)
        x = x_p + H @ alpha
        obj = 0.5 * cp.quad_form(x, cp.psd_wrap(Q)) + d @ x
        cons = [x <= capacity, x >= -capacity]
        prob = cp.Problem(cp.Minimize(obj), cons)
        prob.solve(solver=cp.OSQP, verbose=False)
        if alpha.value is not None:
            return np.asarray(alpha.value).reshape(-1)




    from scipy.optimize import minimize

    Q_H = H.T @ Q @ H
    g0 = H.T @ (Q @ x_p + d)
    cap = np.asarray(capacity, float).reshape(-1)

    def fun(alpha: np.ndarray) -> float:
        return float(0.5 * alpha @ Q_H @ alpha + g0 @ alpha)

    def jac(alpha: np.ndarray) -> np.ndarray:
        return Q_H @ alpha + g0

    def ineq(alpha: np.ndarray) -> np.ndarray:
        x = x_p + H @ alpha
        return np.concatenate([cap - x, cap + x])

    def ineq_jac(_alpha: np.ndarray) -> np.ndarray:
        return np.vstack([-H, H])

    result = minimize(
        fun,
        np.zeros(beta_1),
        method="SLSQP",
        jac=jac,
        constraints=[{"type": "ineq", "fun": ineq, "jac": ineq_jac}],
        options={"maxiter": int(max_iter), "ftol": 1e-10, "disp": False},
    )
    alpha = np.asarray(result.x, float).reshape(-1)
    x = x_p + H @ alpha
    if (not result.success) or np.any(np.abs(x) > cap + 1e-6):
        raise RuntimeError(
            "Capacity-constrained harmonic QP did not converge to a feasible "
            f"solution: {result.message}"
        )
    return alpha





def solve_convex_general(
    H: np.ndarray,
    x_p: np.ndarray,
    phi_terms: Callable[["cp.Expression"], "cp.Expression"],
    capacity: np.ndarray | None = None,
) -> np.ndarray:
    """Minimise a general convex cvxpy cost over ``alpha``.

    ``phi_terms(x)`` must return a scalar convex cvxpy expression of the flow
    ``x``. Requires cvxpy.
    """
    if not _HAVE_CVXPY:
        raise RuntimeError("General convex solve requires cvxpy.")
    beta_1 = H.shape[1]
    if beta_1 == 0:
        return np.zeros(0)
    alpha = cp.Variable(beta_1)
    x = x_p + H @ alpha
    cons = []
    if capacity is not None:
        cons += [x <= capacity, x >= -capacity]
    prob = cp.Problem(cp.Minimize(phi_terms(x)), cons)
    prob.solve(verbose=False)
    return np.asarray(alpha.value).reshape(-1)





def harmonic_offload(
    cx: CellComplex,
    b: np.ndarray,
    Q: np.ndarray,
    d: np.ndarray,
    c: np.ndarray | None = None,
    capacity: np.ndarray | None = None,
    harmonic: HarmonicSpace | None = None,
    x_p: np.ndarray | None = None,
) -> HarmonicSolution:
    """End-to-end Betti-reduced harmonic offloading for a quadratic cost.

    Parameters
    ----------
    cx:
        Cell complex.
    b, c:
        Server-balance and workflow-circulation requirements.
    Q, d:
        Quadratic network cost ``J(x) = 1/2 x^T Q x + d^T x`` (``Q >> 0``).
    capacity:
        Optional per-edge capacity (elementwise ``|x_e| <= capacity_e``).
    harmonic, x_p:
        Optionally pass precomputed harmonic basis / particular flow to avoid
        recomputation across many task decisions on the same topology.
    """
    if harmonic is None:
        harmonic = harmonic_basis(cx)
    H = harmonic.H
    if x_p is None:
        x_p = particular_flow(cx, b, c)

    def J(x: np.ndarray) -> float:
        return float(0.5 * x @ Q @ x + d @ x)

    cost_p = J(x_p)

    if capacity is None:
        alpha, x_star, reduction = solve_quadratic_closed_form(H, x_p, Q, d)
        method = "closed_form"
    else:
        alpha = solve_quadratic_capacity(H, x_p, Q, d, capacity)
        x_star = x_p + (H @ alpha if H.shape[1] else 0.0)
        reduction = cost_p - J(x_star)
        method = "capacity_qp"

    cost_star = J(x_star)
    feasible = True
    if capacity is not None:
        feasible = bool(np.all(np.abs(x_star) <= capacity + 1e-6))

    return HarmonicSolution(
        alpha=alpha,
        x=x_star,
        x_p=x_p,
        cost=cost_star,
        cost_particular=cost_p,
        cost_reduction=reduction,
        beta_1=harmonic.beta_1,
        n_edges=cx.n_edges,
        feasible=feasible,
        method=method,
    )

"""Capacitated multi-commodity harmonic routing for cooperative IIoT offloading.

This module implements the corrected formulation requested by the independent
scientific audit.  Every task/workflow is a separate commodity, so traffic in
opposite directions never cancels in the physical capacity constraint.

For commodity k,

    x_k = x_{p,k} + H alpha_k,

where x_{p,k} satisfies the node-balance and operational workflow constraints
and H spans ker(B1) intersect ker(B2.T).  Shared physical link capacity is

    sum_k |x_{k,e}| <= C_e.

The reduced solver optimises the K*beta_1 harmonic coordinates.  A matched full-space numerical reference solves the same smooth convex model over all K*|E| edge-flow variables and is intended only for small equivalence checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import minimize

from .cell_complex import CellComplex
from .feasible_flow import particular_flow
from .hodge import HarmonicSpace, harmonic_basis


@dataclass(frozen=True)
class CommodityDemand:
    """One task/workflow traffic commodity.

    Parameters
    ----------
    b:
        Node divergence. Positive entries import traffic, negative entries
        export traffic.
    c:
        Operational workflow measurement B2.T x = c.  It must be derived from
        a physically defined workflow curl signal, not copied from a data-size
        scalar.
    name:
        Optional diagnostic label.
    """

    b: np.ndarray
    c: np.ndarray | None = None
    name: str = ""


@dataclass(frozen=True)
class MultiCommodityCost:
    """Convex deadline-aware cost on non-cancelling physical link load.

    Let ``s_{k,e}=sqrt(x_{k,e}^2+eps^2)`` and
    ``l_e=sum_k s_{k,e}``.  The objective is

        J = sum_e [0.5*q_e*l_e^2 + d_e*l_e]
            + sum_{k,e} w_{k,e}*s_{k,e}
            + 0.5*commodity_ridge*sum_{k,e} x_{k,e}^2.

    ``q`` controls shared congestion, ``d`` captures persistent link backlog
    and energy, and ``commodity_linear`` is an optional K-by-|E| matrix used
    for deadline/urgency-aware per-task transmission time.  All coefficients
    are non-negative, so the problem remains convex.
    """

    q: np.ndarray
    d: np.ndarray
    smooth_eps: float = 1e-6
    commodity_ridge: float = 1e-8
    commodity_linear: np.ndarray | None = None

    def __post_init__(self) -> None:
        q = np.asarray(self.q, dtype=float).reshape(-1)
        d = np.asarray(self.d, dtype=float).reshape(-1)
        if q.shape != d.shape:
            raise ValueError("q and d must have the same shape")
        if np.any(q < 0) or np.any(d < 0):
            raise ValueError("q and d must be non-negative")
        if self.smooth_eps <= 0:
            raise ValueError("smooth_eps must be positive")
        W = self.commodity_linear
        if W is not None:
            W = np.asarray(W, dtype=float)
            if W.ndim != 2 or W.shape[1] != q.size:
                raise ValueError("commodity_linear must have shape (K, |E|)")
            if np.any(W < 0):
                raise ValueError("commodity_linear must be non-negative")
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "d", d)
        object.__setattr__(self, "commodity_linear", W)

    def _check_X(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.q.size:
            raise ValueError("X must have shape (K, |E|)")
        if self.commodity_linear is not None and self.commodity_linear.shape != X.shape:
            raise ValueError("commodity_linear shape must match X")
        return X

    def load(self, X: np.ndarray) -> np.ndarray:
        X = self._check_X(X)
        return np.sum(np.sqrt(X * X + self.smooth_eps**2), axis=0)

    def value(self, X: np.ndarray) -> float:
        X = self._check_X(X)
        sabs = np.sqrt(X * X + self.smooth_eps**2)
        load = np.sum(sabs, axis=0)
        value = np.sum(0.5 * self.q * load * load + self.d * load)
        if self.commodity_linear is not None:
            value += np.sum(self.commodity_linear * sabs)
        value += 0.5 * self.commodity_ridge * np.sum(X * X)
        return float(value)

    def gradient_x(self, X: np.ndarray) -> np.ndarray:
        X = self._check_X(X)
        sabs = np.sqrt(X * X + self.smooth_eps**2)
        load = np.sum(sabs, axis=0)
        marginal = self.q * load + self.d
        grad = marginal[None, :] * (X / sabs) + self.commodity_ridge * X
        if self.commodity_linear is not None:
            grad += self.commodity_linear * (X / sabs)
        return grad


@dataclass
class MultiCommoditySolution:
    X: np.ndarray
    X_p: np.ndarray
    alpha: np.ndarray
    load: np.ndarray
    objective: float
    success: bool
    status: str
    method: str
    beta_1: int
    n_commodities: int
    n_edges: int
    capacity_violation: float
    equality_violation: float
    solve_time_s: float
    iterations: int

    @property
    def reduced_dimension(self) -> int:
        return self.n_commodities * self.beta_1

    @property
    def full_dimension(self) -> int:
        return self.n_commodities * self.n_edges





def workflow_curl_signal(
    cx: CellComplex,
    face_id: int,
    magnitude: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the registered canonical face template and its signature.

    The caller must supply a protocol-defined signed transaction magnitude.
    With one active face, ``q_wf`` has one non-zero coefficient,
    ``x_wf = B2 q_wf``, and ``c = B2.T x_wf``.  The construction guarantees
    algebraic consistency; it does not by itself establish the physical
    validity of the workflow or enforce packet order/per-edge minima.  Those
    semantics are stated explicitly in :mod:`workflow_semantics`.
    """
    if cx.n_faces == 0:
        return np.zeros(cx.n_edges), np.zeros(0)
    if not (0 <= face_id < cx.n_faces):
        raise ValueError("face_id is outside the cell complex")
    q_wf = np.zeros(cx.n_faces)
    q_wf[face_id] = float(magnitude)
    x_wf = cx.B2 @ q_wf
    c = cx.B2.T @ x_wf
    return x_wf, c


def commodity_from_source_sink(
    cx: CellComplex,
    source: int,
    sink: int,
    volume: float,
    workflow_face: int | None = None,
    workflow_magnitude: float = 0.0,
    name: str = "",
) -> CommodityDemand:
    """Create one task commodity with source/sink and optional workflow curl."""
    if source == sink:
        raise ValueError("source and sink must differ")
    if volume < 0:
        raise ValueError("volume must be non-negative")
    b = np.zeros(cx.n_nodes)
    b[source] -= float(volume)
    b[sink] += float(volume)
    c: np.ndarray | None
    if cx.n_faces and workflow_face is not None and workflow_magnitude != 0.0:
        _, c = workflow_curl_signal(cx, workflow_face, workflow_magnitude)
    elif cx.n_faces:
        c = np.zeros(cx.n_faces)
    else:
        c = None
    return CommodityDemand(b=b, c=c, name=name)





def particular_flows(
    cx: CellComplex,
    commodities: Sequence[CommodityDemand],
) -> np.ndarray:
    """Stack minimum-norm particular flows, shape (K, |E|)."""
    if not commodities:
        raise ValueError("at least one commodity is required")
    rows = []
    for com in commodities:
        rows.append(particular_flow(cx, com.b, com.c))
    return np.vstack(rows)


def shared_physical_load(X: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Physical load sum_k |x_k,e|, never signed aggregate flow."""
    X = np.asarray(X, dtype=float)
    if eps > 0:
        return np.sum(np.sqrt(X * X + eps * eps), axis=0)
    return np.sum(np.abs(X), axis=0)


def equality_violation(
    cx: CellComplex,
    commodities: Sequence[CommodityDemand],
    X: np.ndarray,
) -> float:
    """Maximum equality residual over all commodities."""
    worst = 0.0
    for k, com in enumerate(commodities):
        worst = max(worst, float(np.linalg.norm(cx.B1 @ X[k] - com.b)))
        if cx.n_faces:
            cc = np.zeros(cx.n_faces) if com.c is None else np.asarray(com.c, float)
            worst = max(worst, float(np.linalg.norm(cx.B2.T @ X[k] - cc)))
    return worst





def _reshape_alpha(z: np.ndarray, K: int, beta: int) -> np.ndarray:
    return np.asarray(z, dtype=float).reshape(K, beta)


def solve_multicommodity_harmonic(
    cx: CellComplex,
    commodities: Sequence[CommodityDemand],
    cost: MultiCommodityCost,
    capacity: np.ndarray,
    harmonic: HarmonicSpace | None = None,
    X_p: np.ndarray | None = None,
    alpha0: np.ndarray | None = None,
    max_iter: int = 800,
    tol: float = 1e-8,
) -> MultiCommoditySolution:
    """Solve the shared-capacity multi-commodity problem in harmonic space.

    Equality constraints are satisfied by construction.  SLSQP handles the
    convex shared-capacity inequalities.  The solver starts from alpha=0 and
    may start infeasible; SLSQP's feasibility restoration is then used.
    """
    t0 = perf_counter()
    if harmonic is None:
        harmonic = harmonic_basis(cx)
    H = harmonic.H
    beta = harmonic.beta_1
    K = len(commodities)
    m = cx.n_edges
    cap = np.asarray(capacity, dtype=float).reshape(-1)
    if cap.shape[0] != m or np.any(cap <= 0):
        raise ValueError("capacity must be positive and have length |E|")
    if cost.q.shape[0] != m:
        raise ValueError("cost vectors must have length |E|")
    if X_p is None:
        X_p = particular_flows(cx, commodities)
    X_p = np.asarray(X_p, dtype=float).reshape(K, m)

    if beta == 0:
        load = cost.load(X_p)
        cap_v = float(np.max(np.maximum(load - cap, 0.0)))
        eq_v = equality_violation(cx, commodities, X_p)
        success = cap_v <= 1e-7 and eq_v <= 1e-7
        return MultiCommoditySolution(
            X=X_p.copy(), X_p=X_p.copy(), alpha=np.zeros((K, 0)), load=load,
            objective=cost.value(X_p), success=success,
            status="beta_1_zero" if success else "beta_1_zero_infeasible",
            method="harmonic_reduced_slsqp", beta_1=0, n_commodities=K,
            n_edges=m, capacity_violation=cap_v, equality_violation=eq_v,
            solve_time_s=perf_counter() - t0, iterations=0,
        )

    def unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        A = _reshape_alpha(z, K, beta)
        X = X_p + A @ H.T
        return A, X

    def fun(z: np.ndarray) -> float:
        return cost.value(unpack(z)[1])

    def jac(z: np.ndarray) -> np.ndarray:
        _A, X = unpack(z)
        gx = cost.gradient_x(X)

        return (gx @ H).reshape(-1)

    def cap_fun(z: np.ndarray) -> np.ndarray:
        _A, X = unpack(z)
        return cap - cost.load(X)

    def cap_jac(z: np.ndarray) -> np.ndarray:
        _A, X = unpack(z)
        sabs = np.sqrt(X * X + cost.smooth_eps**2)
        ratio = X / sabs

        J = np.empty((m, K * beta))
        for k in range(K):
            J[:, k * beta:(k + 1) * beta] = -(ratio[k, :, None] * H)
        return J

    if alpha0 is None:
        z0 = np.zeros(K * beta)
    else:
        alpha0 = np.asarray(alpha0, dtype=float)
        if alpha0.shape != (K, beta):
            raise ValueError("alpha0 must have shape (K, beta_1)")
        z0 = alpha0.reshape(-1).copy()





    result = minimize(
        fun,
        z0,
        method="SLSQP",
        jac=jac,
        constraints=[{"type": "ineq", "fun": cap_fun, "jac": cap_jac}],
        options={"maxiter": int(max_iter), "ftol": float(tol), "disp": False},
    )
    solver_method = "harmonic_reduced_slsqp_direct"

    A, X = unpack(result.x)
    load = cost.load(X)
    cap_v = float(np.max(np.maximum(load - cap, 0.0)))
    eq_v = equality_violation(cx, commodities, X)
    success = bool(result.success and cap_v <= 2e-6 and eq_v <= 2e-7)
    return MultiCommoditySolution(
        X=X, X_p=X_p, alpha=A, load=load, objective=cost.value(X),
        success=success, status=str(result.message), method=solver_method,
        beta_1=beta, n_commodities=K, n_edges=m,
        capacity_violation=cap_v, equality_violation=eq_v,
        solve_time_s=perf_counter() - t0, iterations=int(getattr(result, "nit", 0)),
    )



def solve_multicommodity_harmonic_feasibility_projection(
    cx: CellComplex,
    commodities: Sequence[CommodityDemand],
    cost: MultiCommodityCost,
    capacity: np.ndarray,
    harmonic: HarmonicSpace | None = None,
    X_p: np.ndarray | None = None,
    alpha0: np.ndarray | None = None,
    max_iter: int = 300,
    tol: float = 1e-7,
) -> MultiCommoditySolution:
    """Return the minimum-harmonic-norm capacity-feasible correction.

    The equality-feasible particular flow can violate shared link capacity even
    when another flow in the same affine harmonic set is feasible.  Screening
    a placement solely at ``alpha=0`` can therefore reject a genuinely feasible
    action.  This convex projection solves

        min  0.5 ||alpha||_2^2
        s.t. load(X_p + alpha H^T) <= capacity.

    It is used only as a feasibility-corrected placement screen.  The selected
    placement is still re-solved with the full routing objective.
    """
    t0 = perf_counter()
    if harmonic is None:
        harmonic = harmonic_basis(cx)
    H = harmonic.H
    beta = harmonic.beta_1
    K = len(commodities)
    m = cx.n_edges
    cap = np.asarray(capacity, dtype=float).reshape(-1)
    if cap.shape[0] != m or np.any(cap <= 0):
        raise ValueError("capacity must be positive and have length |E|")
    if X_p is None:
        X_p = particular_flows(cx, commodities)
    X_p = np.asarray(X_p, dtype=float).reshape(K, m)

    load0 = cost.load(X_p)
    cap_v0 = float(np.max(np.maximum(load0 - cap, 0.0)))
    eq_v0 = equality_violation(cx, commodities, X_p)
    if cap_v0 <= 2e-6 and eq_v0 <= 2e-7:
        return MultiCommoditySolution(
            X=X_p.copy(), X_p=X_p.copy(), alpha=np.zeros((K, beta)),
            load=load0, objective=cost.value(X_p), success=True,
            status="particular_already_capacity_feasible",
            method="harmonic_feasibility_projection", beta_1=beta,
            n_commodities=K, n_edges=m, capacity_violation=cap_v0,
            equality_violation=eq_v0, solve_time_s=perf_counter() - t0,
            iterations=0,
        )

    if beta == 0:
        return MultiCommoditySolution(
            X=X_p.copy(), X_p=X_p.copy(), alpha=np.zeros((K, 0)),
            load=load0, objective=cost.value(X_p), success=False,
            status="beta_1_zero_capacity_infeasible",
            method="harmonic_feasibility_projection", beta_1=0,
            n_commodities=K, n_edges=m, capacity_violation=cap_v0,
            equality_violation=eq_v0, solve_time_s=perf_counter() - t0,
            iterations=0,
        )

    def unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        A = np.asarray(z, dtype=float).reshape(K, beta)
        return A, X_p + A @ H.T

    def fun(z: np.ndarray) -> float:
        return float(0.5 * np.dot(z, z))

    def jac(z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=float)

    def cap_fun(z: np.ndarray) -> np.ndarray:
        return cap - cost.load(unpack(z)[1])

    def cap_jac(z: np.ndarray) -> np.ndarray:
        _A, X = unpack(z)
        sabs = np.sqrt(X * X + cost.smooth_eps**2)
        ratio = X / sabs
        J = np.empty((m, K * beta))
        for k in range(K):
            J[:, k * beta:(k + 1) * beta] = -(ratio[k, :, None] * H)
        return J

    if alpha0 is None:
        z0 = np.zeros(K * beta)
    else:
        a0 = np.asarray(alpha0, dtype=float)
        if a0.shape != (K, beta):
            raise ValueError("alpha0 must have shape (K, beta_1)")
        z0 = a0.reshape(-1).copy()

    result = minimize(
        fun, z0, method="SLSQP", jac=jac,
        constraints=[{"type": "ineq", "fun": cap_fun, "jac": cap_jac}],
        options={"maxiter": int(max_iter), "ftol": float(tol), "disp": False},
    )
    A, X = unpack(result.x)
    load = cost.load(X)
    cap_v = float(np.max(np.maximum(load - cap, 0.0)))
    eq_v = equality_violation(cx, commodities, X)
    success = bool(result.success and cap_v <= 2e-6 and eq_v <= 2e-7)
    return MultiCommoditySolution(
        X=X, X_p=X_p, alpha=A, load=load, objective=cost.value(X),
        success=success, status=str(result.message),
        method="harmonic_feasibility_projection", beta_1=beta,
        n_commodities=K, n_edges=m, capacity_violation=cap_v,
        equality_violation=eq_v, solve_time_s=perf_counter() - t0,
        iterations=int(getattr(result, "nit", 0)),
    )





def generic_stacked_nullspace(
    cx: CellComplex,
    tol: float = 1e-9,
) -> np.ndarray:
    """Return an orthonormal basis of ``ker([B1; B2.T])``.

    This control deliberately uses only the stacked linear constraint matrix;
    it does not invoke Hodge terminology or the edge Laplacian.  Algebraically
    the returned subspace must equal the harmonic space, although its columns
    may be rotated or sign-flipped.  It is used in R4-A4 to separate the
    classical null-space elimination mechanism from the operational
    cell-complex interpretation.
    """
    from scipy.linalg import null_space

    A = cx.B1 if cx.n_faces == 0 else np.vstack([cx.B1, cx.B2.T])
    N = null_space(A, rcond=float(tol))
    if N.size == 0:
        return np.zeros((cx.n_edges, 0), dtype=float)
    return np.asarray(N, dtype=float)


def solve_multicommodity_generic_nullspace(
    cx: CellComplex,
    commodities: Sequence[CommodityDemand],
    cost: MultiCommodityCost,
    capacity: np.ndarray,
    N: np.ndarray | None = None,
    X_p: np.ndarray | None = None,
    z0: np.ndarray | None = None,
    max_iter: int = 800,
    tol: float = 1e-8,
) -> MultiCommoditySolution:
    """Solve the matched workflow-feasible problem in generic null coordinates.

    The decision form is ``X = X_p + Z N.T``.  This is intentionally the same
    mathematical elimination used by the harmonic solver but without the
    topological interpretation.  Equality feasibility is preserved by
    construction and shared non-cancelling capacities are enforced by SLSQP.
    """
    t0 = perf_counter()
    if N is None:
        N = generic_stacked_nullspace(cx)
    N = np.asarray(N, dtype=float)
    if N.ndim != 2 or N.shape[0] != cx.n_edges:
        raise ValueError("N must have shape (|E|, nullity)")
    nullity = int(N.shape[1])
    K = len(commodities)
    m = cx.n_edges
    cap = np.asarray(capacity, dtype=float).reshape(-1)
    if cap.shape[0] != m or np.any(cap <= 0):
        raise ValueError("capacity must be positive and have length |E|")
    if X_p is None:
        X_p = particular_flows(cx, commodities)
    X_p = np.asarray(X_p, dtype=float).reshape(K, m)

    if nullity == 0:
        load = cost.load(X_p)
        cap_v = float(np.max(np.maximum(load - cap, 0.0)))
        eq_v = equality_violation(cx, commodities, X_p)
        success = cap_v <= 1e-7 and eq_v <= 1e-7
        return MultiCommoditySolution(
            X=X_p.copy(), X_p=X_p.copy(), alpha=np.zeros((K, 0)), load=load,
            objective=cost.value(X_p), success=success,
            status="nullity_zero" if success else "nullity_zero_infeasible",
            method="generic_nullspace_slsqp", beta_1=0, n_commodities=K,
            n_edges=m, capacity_violation=cap_v, equality_violation=eq_v,
            solve_time_s=perf_counter() - t0, iterations=0,
        )

    def unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = np.asarray(z, dtype=float).reshape(K, nullity)
        return Z, X_p + Z @ N.T

    def fun(z: np.ndarray) -> float:
        return cost.value(unpack(z)[1])

    def jac(z: np.ndarray) -> np.ndarray:
        _Z, X = unpack(z)
        return (cost.gradient_x(X) @ N).reshape(-1)

    def cap_fun(z: np.ndarray) -> np.ndarray:
        return cap - cost.load(unpack(z)[1])

    def cap_jac(z: np.ndarray) -> np.ndarray:
        _Z, X = unpack(z)
        sabs = np.sqrt(X * X + cost.smooth_eps**2)
        ratio = X / sabs
        J = np.empty((m, K * nullity))
        for k in range(K):
            J[:, k * nullity:(k + 1) * nullity] = -(ratio[k, :, None] * N)
        return J

    if z0 is None:
        start = np.zeros(K * nullity)
    else:
        z0 = np.asarray(z0, dtype=float)
        if z0.shape != (K, nullity):
            raise ValueError("z0 must have shape (K, nullity)")
        start = z0.reshape(-1).copy()

    result = minimize(
        fun,
        start,
        method="SLSQP",
        jac=jac,
        constraints=[{"type": "ineq", "fun": cap_fun, "jac": cap_jac}],
        options={"maxiter": int(max_iter), "ftol": float(tol), "disp": False},
    )
    Z, X = unpack(result.x)
    load = cost.load(X)
    cap_v = float(np.max(np.maximum(load - cap, 0.0)))
    eq_v = equality_violation(cx, commodities, X)
    success = bool(result.success and cap_v <= 2e-6 and eq_v <= 2e-7)
    return MultiCommoditySolution(
        X=X, X_p=X_p, alpha=Z, load=load, objective=cost.value(X),
        success=success, status=str(result.message),
        method="generic_nullspace_slsqp", beta_1=nullity,
        n_commodities=K, n_edges=m, capacity_violation=cap_v,
        equality_violation=eq_v, solve_time_s=perf_counter() - t0,
        iterations=int(getattr(result, "nit", 0)),
    )





def solve_multicommodity_workflow_repair(
    cx: CellComplex,
    commodities: Sequence[CommodityDemand],
    cost: MultiCommodityCost,
    capacity: np.ndarray,
    X_graph: np.ndarray,
    secondary_cost_weight: float = 1e-4,
    X0: np.ndarray | None = None,
    max_iter: int = 1400,
    tol: float = 1e-9,
) -> MultiCommoditySolution:
    """Project a graph-only flow into the registered workflow-feasible set.

    The primary objective is minimum squared deviation from ``X_graph``;
    ``secondary_cost_weight`` adds a small matched congestion cost to resolve
    non-unique repairs.  Node conservation, workflow equalities, and shared
    physical capacity are imposed explicitly in full edge variables.  The
    routine is a baseline/diagnostic, not part of HARMONIC-COOP.
    """
    t0 = perf_counter()
    K = len(commodities)
    m = cx.n_edges
    cap = np.asarray(capacity, dtype=float).reshape(-1)
    X_graph = np.asarray(X_graph, dtype=float).reshape(K, m)
    if secondary_cost_weight < 0:
        raise ValueError("secondary_cost_weight must be non-negative")
    if X0 is None:
        X0 = particular_flows(cx, commodities)
    X0 = np.asarray(X0, dtype=float).reshape(K, m)

    A_single = cx.B1 if cx.n_faces == 0 else np.vstack([cx.B1, cx.B2.T])
    U, s, _Vt = np.linalg.svd(A_single, full_matrices=False)
    rank = int(np.sum(s > 1e-10))
    R = U[:, :rank].T
    A_red = R @ A_single
    rhs_rows = []
    for com in commodities:
        if cx.n_faces:
            cc = np.zeros(cx.n_faces) if com.c is None else np.asarray(com.c, float)
            r_full = np.concatenate([np.asarray(com.b, float), cc])
        else:
            r_full = np.asarray(com.b, float)
        rhs_rows.append(R @ r_full)
    rhs_rows = np.vstack(rhs_rows)

    def unpack(z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=float).reshape(K, m)

    def fun(z: np.ndarray) -> float:
        X = unpack(z)
        delta = X - X_graph
        return float(0.5 * np.sum(delta * delta) + secondary_cost_weight * cost.value(X))

    def jac(z: np.ndarray) -> np.ndarray:
        X = unpack(z)
        return (X - X_graph + secondary_cost_weight * cost.gradient_x(X)).reshape(-1)

    def eq_fun(z: np.ndarray) -> np.ndarray:
        X = unpack(z)
        return np.concatenate([A_red @ X[k] - rhs_rows[k] for k in range(K)])

    def eq_jac(_z: np.ndarray) -> np.ndarray:
        out = np.zeros((K * rank, K * m))
        for k in range(K):
            out[k * rank:(k + 1) * rank, k * m:(k + 1) * m] = A_red
        return out

    def cap_fun(z: np.ndarray) -> np.ndarray:
        return cap - cost.load(unpack(z))

    def cap_jac(z: np.ndarray) -> np.ndarray:
        X = unpack(z)
        sabs = np.sqrt(X * X + cost.smooth_eps**2)
        ratio = X / sabs
        J = np.zeros((m, K * m))
        for k in range(K):
            J[:, k * m:(k + 1) * m] = -np.diag(ratio[k])
        return J

    result = minimize(
        fun,
        X0.reshape(-1),
        method="SLSQP",
        jac=jac,
        constraints=[
            {"type": "eq", "fun": eq_fun, "jac": eq_jac},
            {"type": "ineq", "fun": cap_fun, "jac": cap_jac},
        ],
        options={"maxiter": int(max_iter), "ftol": float(tol), "disp": False},
    )
    X = unpack(result.x)
    load = cost.load(X)
    cap_v = float(np.max(np.maximum(load - cap, 0.0)))
    eq_v = equality_violation(cx, commodities, X)
    success = bool(result.success and cap_v <= 3e-6 and eq_v <= 3e-6)
    return MultiCommoditySolution(
        X=X, X_p=X0.copy(), alpha=np.zeros((K, 0)), load=load,
        objective=cost.value(X), success=success, status=str(result.message),
        method="workflow_feasibility_repair", beta_1=generic_stacked_nullspace(cx).shape[1],
        n_commodities=K, n_edges=m, capacity_violation=cap_v,
        equality_violation=eq_v, solve_time_s=perf_counter() - t0,
        iterations=int(getattr(result, "nit", 0)),
    )


def solve_multicommodity_workflow_repair_nullspace(
    cx: CellComplex,
    commodities: Sequence[CommodityDemand],
    cost: MultiCommodityCost,
    capacity: np.ndarray,
    X_graph: np.ndarray,
    N: np.ndarray | None = None,
    X_p: np.ndarray | None = None,
    secondary_cost_weight: float = 1e-4,
    max_iter: int = 900,
    tol: float = 1e-8,
) -> MultiCommoditySolution:
    """Minimum-deviation workflow repair in generic null-space coordinates.

    Unlike :func:`solve_multicommodity_workflow_repair`, this routine eliminates
    the registered equality constraints before optimization.  It remains a
    generic repair baseline: the objective is proximity to the graph-only CEC
    route, not HARMONIC-COOP's routing objective.
    """
    t0 = perf_counter()
    if N is None:
        N = generic_stacked_nullspace(cx)
    N = np.asarray(N, dtype=float)
    K = len(commodities)
    m = cx.n_edges
    nullity = int(N.shape[1])
    cap = np.asarray(capacity, dtype=float).reshape(-1)
    X_graph = np.asarray(X_graph, dtype=float).reshape(K, m)
    if X_p is None:
        X_p = particular_flows(cx, commodities)
    X_p = np.asarray(X_p, dtype=float).reshape(K, m)
    if secondary_cost_weight < 0:
        raise ValueError("secondary_cost_weight must be non-negative")

    if nullity == 0:
        X = X_p.copy()
        load = cost.load(X)
        cap_v = float(np.max(np.maximum(load - cap, 0.0)))
        eq_v = equality_violation(cx, commodities, X)
        return MultiCommoditySolution(
            X=X, X_p=X_p, alpha=np.zeros((K, 0)), load=load,
            objective=cost.value(X), success=cap_v <= 2e-6 and eq_v <= 2e-7,
            status="nullity_zero_repair", method="workflow_repair_nullspace",
            beta_1=0, n_commodities=K, n_edges=m,
            capacity_violation=cap_v, equality_violation=eq_v,
            solve_time_s=perf_counter() - t0, iterations=0,
        )





    Z_projection = (X_graph - X_p) @ N
    X_projection = X_p + Z_projection @ N.T
    projection_load = cost.load(X_projection)
    projection_cap_v = float(np.max(np.maximum(projection_load - cap, 0.0)))
    projection_eq_v = equality_violation(cx, commodities, X_projection)
    if secondary_cost_weight == 0.0 and projection_cap_v <= 2e-6:
        return MultiCommoditySolution(
            X=X_projection, X_p=X_p, alpha=Z_projection, load=projection_load,
            objective=cost.value(X_projection), success=projection_eq_v <= 2e-7,
            status="closed_form_orthogonal_projection",
            method="workflow_repair_nullspace_projection", beta_1=nullity,
            n_commodities=K, n_edges=m, capacity_violation=projection_cap_v,
            equality_violation=projection_eq_v,
            solve_time_s=perf_counter() - t0, iterations=0,
        )

    def unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = np.asarray(z, dtype=float).reshape(K, nullity)
        return Z, X_p + Z @ N.T

    def fun(z: np.ndarray) -> float:
        _Z, X = unpack(z)
        delta = X - X_graph
        return float(0.5 * np.sum(delta * delta) + secondary_cost_weight * cost.value(X))

    def jac(z: np.ndarray) -> np.ndarray:
        _Z, X = unpack(z)
        gx = X - X_graph + secondary_cost_weight * cost.gradient_x(X)
        return (gx @ N).reshape(-1)

    def cap_fun(z: np.ndarray) -> np.ndarray:
        return cap - cost.load(unpack(z)[1])

    def cap_jac(z: np.ndarray) -> np.ndarray:
        _Z, X = unpack(z)
        sabs = np.sqrt(X * X + cost.smooth_eps**2)
        ratio = X / sabs
        J = np.empty((m, K * nullity))
        for k in range(K):
            J[:, k * nullity:(k + 1) * nullity] = -(ratio[k, :, None] * N)
        return J

    result = minimize(
        fun,
        Z_projection.reshape(-1),
        method="SLSQP",
        jac=jac,
        constraints=[{"type": "ineq", "fun": cap_fun, "jac": cap_jac}],
        options={"maxiter": int(max_iter), "ftol": float(tol), "disp": False},
    )
    Z, X = unpack(result.x)
    load = cost.load(X)
    cap_v = float(np.max(np.maximum(load - cap, 0.0)))
    eq_v = equality_violation(cx, commodities, X)
    success = bool(result.success and cap_v <= 2e-6 and eq_v <= 2e-7)
    return MultiCommoditySolution(
        X=X, X_p=X_p, alpha=Z, load=load, objective=cost.value(X),
        success=success, status=str(result.message),
        method="workflow_repair_nullspace", beta_1=nullity,
        n_commodities=K, n_edges=m, capacity_violation=cap_v,
        equality_violation=eq_v, solve_time_s=perf_counter() - t0,
        iterations=int(getattr(result, "nit", 0)),
    )





def solve_multicommodity_shortest_path(
    cx: CellComplex,
    commodities: Sequence[CommodityDemand],
    cost: MultiCommodityCost,
    capacity: np.ndarray,
    beta_1_value: int = 0,
) -> MultiCommoditySolution:
    """Route each commodity on a residual-capacity shortest path.

    This is a deliberately graph-only internal baseline.  It satisfies each
    commodity's node balance and the shared no-cancellation capacity, but it
    does not enforce ``B2.T x = c``.  Workflow residuals are therefore reported
    separately by the dynamic evaluator rather than hidden.
    """
    import networkx as nx

    t0 = perf_counter()
    K = len(commodities)
    m = cx.n_edges
    cap = np.asarray(capacity, dtype=float).reshape(-1)
    if cap.shape[0] != m:
        raise ValueError("capacity must have length |E|")

    X = np.zeros((K, m), dtype=float)
    residual = cap.copy()
    edge_index: dict[tuple[int, int], tuple[int, int]] = {}
    for e, (i, j) in enumerate(cx.edges):
        edge_index[(i, j)] = (e, +1)
        edge_index[(j, i)] = (e, -1)


    order = []
    for k, com in enumerate(commodities):
        b = np.asarray(com.b, float)
        volume = float(np.sum(b[b > 0]))
        order.append((-volume, k))
    order.sort()

    status = "graph_shortest_path"
    success = True
    for _neg_volume, k in order:
        com = commodities[k]
        b = np.asarray(com.b, float)
        sources = np.where(b < -1e-10)[0]
        sinks = np.where(b > 1e-10)[0]
        if len(sources) != 1 or len(sinks) != 1:
            success = False
            status = "unsupported_multisource_graph_baseline"
            break
        src, dst = int(sources[0]), int(sinks[0])
        volume = float(b[dst])

        G = nx.Graph()
        G.add_nodes_from(range(cx.n_nodes))
        for e, (i, j) in enumerate(cx.edges):
            if residual[e] + 1e-10 < volume:
                continue

            w = float(cost.d[e] + cost.q[e] * volume + 1e-9)
            G.add_edge(i, j, weight=w, edge=e)
        try:
            path = nx.shortest_path(G, src, dst, weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            success = False
            status = "no_residual_capacity_path"
            break

        for u, v in zip(path[:-1], path[1:]):
            e, sign = edge_index[(u, v)]
            X[k, e] += sign * volume
            residual[e] -= volume

    load = cost.load(X)
    cap_v = float(np.max(np.maximum(load - cap, 0.0)))
    node_v = 0.0
    for k, com in enumerate(commodities):
        node_v = max(node_v, float(np.linalg.norm(cx.B1 @ X[k] - com.b)))
    success = bool(success and cap_v <= 2e-6 and node_v <= 2e-7)
    return MultiCommoditySolution(
        X=X,
        X_p=X.copy(),
        alpha=np.zeros((K, 0)),
        load=load,
        objective=cost.value(X),
        success=success,
        status=status,
        method="graph_shortest_path",
        beta_1=int(beta_1_value),
        n_commodities=K,
        n_edges=m,
        capacity_violation=cap_v,
        equality_violation=node_v,
        solve_time_s=perf_counter() - t0,
        iterations=0,
    )





def solve_multicommodity_full_reference(
    cx: CellComplex,
    commodities: Sequence[CommodityDemand],
    cost: MultiCommodityCost,
    capacity: np.ndarray,
    X0: np.ndarray | None = None,
    max_iter: int = 1200,
    tol: float = 1e-9,
) -> MultiCommoditySolution:
    """Matched full-space numerical reference over K*|E| variables.

    This solves the same objective and no-cancellation capacity constraint as
    :func:`solve_multicommodity_harmonic`, with explicit equality constraints.
    It is intended for small exactness tests, not online deployment.
    """
    t0 = perf_counter()
    K = len(commodities)
    m = cx.n_edges
    cap = np.asarray(capacity, dtype=float).reshape(-1)
    if X0 is None:
        X0 = particular_flows(cx, commodities)
    X0 = np.asarray(X0, dtype=float).reshape(K, m)


    if cx.n_faces:
        A_single = np.vstack([cx.B1, cx.B2.T])
    else:
        A_single = cx.B1

    U, s, _Vt = np.linalg.svd(A_single, full_matrices=False)
    rank = int(np.sum(s > 1e-10))
    R = U[:, :rank].T
    A_red = R @ A_single

    rhs_rows = []
    for com in commodities:
        if cx.n_faces:
            cc = np.zeros(cx.n_faces) if com.c is None else np.asarray(com.c, float)
            r_full = np.concatenate([np.asarray(com.b, float), cc])
        else:
            r_full = np.asarray(com.b, float)
        rhs_rows.append(R @ r_full)
    rhs_rows = np.vstack(rhs_rows)

    def unpack(z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=float).reshape(K, m)

    def fun(z: np.ndarray) -> float:
        return cost.value(unpack(z))

    def jac(z: np.ndarray) -> np.ndarray:
        return cost.gradient_x(unpack(z)).reshape(-1)

    def eq_fun(z: np.ndarray) -> np.ndarray:
        X = unpack(z)
        return np.concatenate([A_red @ X[k] - rhs_rows[k] for k in range(K)])

    def eq_jac(_z: np.ndarray) -> np.ndarray:
        out = np.zeros((K * rank, K * m))
        for k in range(K):
            out[k * rank:(k + 1) * rank, k * m:(k + 1) * m] = A_red
        return out

    def cap_fun(z: np.ndarray) -> np.ndarray:
        return cap - cost.load(unpack(z))

    def cap_jac(z: np.ndarray) -> np.ndarray:
        X = unpack(z)
        sabs = np.sqrt(X * X + cost.smooth_eps**2)
        ratio = X / sabs
        J = np.zeros((m, K * m))
        for k in range(K):
            J[:, k * m:(k + 1) * m] = -np.diag(ratio[k])
        return J

    result = minimize(
        fun,
        X0.reshape(-1),
        method="SLSQP",
        jac=jac,
        constraints=[
            {"type": "eq", "fun": eq_fun, "jac": eq_jac},
            {"type": "ineq", "fun": cap_fun, "jac": cap_jac},
        ],
        options={"maxiter": int(max_iter), "ftol": float(tol), "disp": False},
    )
    X = unpack(result.x)
    load = cost.load(X)
    cap_v = float(np.max(np.maximum(load - cap, 0.0)))
    eq_v = equality_violation(cx, commodities, X)
    success = bool(result.success and cap_v <= 3e-6 and eq_v <= 3e-6)
    return MultiCommoditySolution(
        X=X, X_p=X0.copy(), alpha=np.zeros((K, 0)), load=load,
        objective=cost.value(X), success=success, status=str(result.message),
        method="full_space_slsqp_reference", beta_1=harmonic_basis(cx).beta_1,
        n_commodities=K, n_edges=m, capacity_violation=cap_v,
        equality_violation=eq_v, solve_time_s=perf_counter() - t0,
        iterations=int(getattr(result, "nit", 0)),
    )


def solve_multicommodity_full_oracle(*args, **kwargs):
    """Deprecated alias for :func:`solve_multicommodity_full_reference`.

    Retained so frozen-stage scripts and release hashes remain traceable. The
    full-space SLSQP solve is a *numerical reference*, not an exact oracle: it
    can and does terminate short of the optimum.
    """
    return solve_multicommodity_full_reference(*args, **kwargs)


def compare_reduced_to_reference(
    reduced: MultiCommoditySolution,
    reference: MultiCommoditySolution,
) -> dict[str, float | bool]:
    """Numerical exactness summary for a matched reduced/reference pair."""
    denom = max(abs(reference.objective), 1e-12)
    return {
        "both_success": bool(reduced.success and reference.success),
        "relative_objective_gap": abs(reduced.objective - reference.objective) / denom,
        "flow_l2_gap": float(np.linalg.norm(reduced.X - reference.X)),
        "reduced_capacity_violation": reduced.capacity_violation,
        "reference_capacity_violation": reference.capacity_violation,
        "reduced_equality_violation": reduced.equality_violation,
        "reference_equality_violation": reference.equality_violation,
    }


def compare_reduced_to_oracle(*args, **kwargs):
    """Deprecated compatibility wrapper for :func:`compare_reduced_to_reference`.

    The returned mapping contains the historical ``oracle_*`` residual keys in
    addition to the preferred ``reference_*`` keys.
    """
    result = compare_reduced_to_reference(*args, **kwargs)
    result["oracle_capacity_violation"] = result["reference_capacity_violation"]
    result["oracle_equality_violation"] = result["reference_equality_violation"]
    return result

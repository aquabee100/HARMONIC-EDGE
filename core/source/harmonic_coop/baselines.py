"""
baselines.py
============

Reference and comparison solvers for cooperative offloading.

* :func:`full_space_quadratic` -- solves the *same* feasibility-constrained
  convex problem directly over all ``|E|`` edge flows. This is the exactness
  oracle: the harmonic solution must match it to numerical tolerance.

* :func:`full_space_kkt` -- closed-form KKT solve of the unconstrained
  equality-constrained quadratic (no capacities), for fast exactness checks.

* :func:`greedy_min_cost_flow` -- a graph baseline that ignores higher-order
  structure and routes each unit of imbalance along a cheapest path.

* :func:`backpressure_routing` -- a lightweight backpressure-style iterative
  router, standing in for the classic dynamic-routing family.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cell_complex import CellComplex

try:
    import cvxpy as cp

    _HAVE_CVXPY = True
except Exception:
    _HAVE_CVXPY = False


@dataclass
class BaselineSolution:
    x: np.ndarray
    cost: float
    feasible: bool
    method: str





def full_space_quadratic(
    cx: CellComplex,
    b: np.ndarray,
    Q: np.ndarray,
    d: np.ndarray,
    c: np.ndarray | None = None,
    capacity: np.ndarray | None = None,
) -> BaselineSolution:
    """Minimise ``1/2 x^T Q x + d^T x`` s.t. ``B1 x = b``, ``B2^T x = c`` and
    optional ``|x| <= capacity`` -- over the full edge space."""
    n = cx.n_edges
    b = np.asarray(b, float).reshape(-1)
    if cx.n_faces > 0:
        cc = np.zeros(cx.n_faces) if c is None else np.asarray(c, float).reshape(-1)
        A = np.vstack([cx.B1, cx.B2.T])
        r = np.concatenate([b, cc])
    else:
        A = cx.B1
        r = b

    if _HAVE_CVXPY:
        x = cp.Variable(n)
        obj = 0.5 * cp.quad_form(x, cp.psd_wrap(Q)) + d @ x
        cons = [A @ x == r]
        if capacity is not None:
            cons += [x <= capacity, x >= -capacity]
        prob = cp.Problem(cp.Minimize(obj), cons)
        solver = cp.OSQP if capacity is not None else cp.CLARABEL
        prob.solve(solver=solver, verbose=False)
        if x.value is None:
            raise RuntimeError(f"cvxpy full-space solve failed: {prob.status}")
        xv = np.asarray(x.value).reshape(-1)
        method = "full_space_cvxpy"
    else:

        from scipy.optimize import minimize
        U, sv, _Vt = np.linalg.svd(A, full_matrices=False)
        rank = int(np.sum(sv > 1e-10))
        R = U[:, :rank].T
        Ar = R @ A
        rr = R @ r
        x0, *_ = np.linalg.lstsq(A, r, rcond=None)

        def fun(xv):
            return float(0.5 * xv @ Q @ xv + d @ xv)

        def jac(xv):
            return Q @ xv + d

        constraints = [{
            "type": "eq",
            "fun": lambda xv: Ar @ xv - rr,
            "jac": lambda _xv: Ar,
        }]
        if capacity is not None:
            cap = np.asarray(capacity, float).reshape(-1)
            constraints.append({
                "type": "ineq",
                "fun": lambda xv: np.concatenate([cap - xv, cap + xv]),
                "jac": lambda _xv: np.vstack([-np.eye(n), np.eye(n)]),
            })
        result = minimize(
            fun, x0, method="SLSQP", jac=jac, constraints=constraints,
            options={"maxiter": 1200, "ftol": 1e-10, "disp": False},
        )
        xv = np.asarray(result.x, float)
        if not result.success:
            raise RuntimeError(f"scipy full-space solve failed: {result.message}")
        method = "full_space_scipy"

    cost = float(0.5 * xv @ Q @ xv + d @ xv)
    eq = float(np.linalg.norm(A @ xv - r))
    feas = eq <= 1e-6
    if capacity is not None:
        feas = bool(feas and np.all(np.abs(xv) <= np.asarray(capacity) + 1e-6))
    return BaselineSolution(x=xv, cost=cost, feasible=feas, method=method)


def full_space_kkt(
    cx: CellComplex,
    b: np.ndarray,
    Q: np.ndarray,
    d: np.ndarray,
    c: np.ndarray | None = None,
) -> BaselineSolution:
    """Closed-form KKT solution of the equality-constrained quadratic.

    Solves  [ Q  A^T ] [x]     [ -d ]
            [ A   0  ] [λ]  =  [  r ]
    with ``A = [B1; B2^T]`` and ``r = [b; c]``. No capacity limits.
    """
    b = np.asarray(b, float).reshape(-1)
    if cx.n_faces > 0:
        cc = np.zeros(cx.n_faces) if c is None else np.asarray(c, float).reshape(-1)
        A = np.vstack([cx.B1, cx.B2.T])
        r = np.concatenate([b, cc])
    else:
        A = cx.B1
        r = b
    n, m = cx.n_edges, A.shape[0]
    KKT = np.block([[Q, A.T], [A, np.zeros((m, m))]])
    rhs = np.concatenate([-d, r])
    sol, *_ = np.linalg.lstsq(KKT, rhs, rcond=None)
    x = sol[:n]
    cost = float(0.5 * x @ Q @ x + d @ x)
    return BaselineSolution(x=x, cost=cost, feasible=True, method="full_space_kkt")





def greedy_min_cost_flow(
    cx: CellComplex,
    b: np.ndarray,
    edge_cost: np.ndarray | None = None,
) -> BaselineSolution:
    """Route imbalance ``b`` along cheapest paths on the underlying graph.

    A deliberately topology-blind baseline: it satisfies ``B1 x = b`` but pays
    no attention to workflow faces or harmonic structure. Uses networkx
    shortest paths on an undirected view with per-edge weights.
    """
    import networkx as nx

    b = np.asarray(b, float).reshape(-1)
    if edge_cost is None:
        edge_cost = np.ones(cx.n_edges)

    G = nx.Graph()
    G.add_nodes_from(range(cx.n_nodes))
    for k, (i, j) in enumerate(cx.edges):
        G.add_edge(i, j, weight=float(edge_cost[k]), eidx=k, orient=(i, j))

    x = np.zeros(cx.n_edges)
    sources = [i for i in range(cx.n_nodes) if b[i] < -1e-12]
    sinks = [i for i in range(cx.n_nodes) if b[i] > 1e-12]
    supply = {i: -b[i] for i in sources}
    demand = {i: b[i] for i in sinks}

    si = 0
    for snk in sinks:
        need = demand[snk]
        while need > 1e-9 and si < len(sources):
            src = sources[si]
            avail = supply[src]
            if avail <= 1e-9:
                si += 1
                continue
            move = min(need, avail)
            try:
                path = nx.shortest_path(G, src, snk, weight="weight")
            except nx.NetworkXNoPath:
                supply[src] = 0.0
                si += 1
                continue
            for u, v in zip(path[:-1], path[1:]):
                data = G[u][v]
                k = data["eidx"]
                oi, oj = data["orient"]
                sign = +1.0 if (oi, oj) == (u, v) else -1.0
                x[k] += sign * move
            need -= move
            supply[src] -= move
            if supply[src] <= 1e-9:
                si += 1


    resid = float(np.linalg.norm(cx.B1 @ x - b))
    return BaselineSolution(
        x=x,
        cost=float(np.sum(edge_cost * np.abs(x))),
        feasible=resid < 1e-6,
        method="greedy_min_cost_flow",
    )





def backpressure_routing(
    cx: CellComplex,
    b: np.ndarray,
    edge_cost: np.ndarray | None = None,
    iters: int = 2000,
    step: float = 0.05,
) -> BaselineSolution:
    """A simple backpressure / gradient router on node potentials.

    Maintains node "queues" q and pushes flow down potential differences; a
    stand-in for the Lyapunov-drift routing family. Converges toward a flow
    satisfying ``B1 x = b`` while keeping ``|x|`` small.
    """
    b = np.asarray(b, float).reshape(-1)
    if edge_cost is None:
        edge_cost = np.ones(cx.n_edges)
    q = np.zeros(cx.n_nodes)
    x = np.zeros(cx.n_edges)
    for _ in range(iters):

        for k, (i, j) in enumerate(cx.edges):
            pressure = (q[i] - q[j]) / edge_cost[k]
            x[k] = pressure
        div = cx.B1 @ x
        q = q + step * (b - div)
    resid = float(np.linalg.norm(cx.B1 @ x - b))
    return BaselineSolution(
        x=x,
        cost=float(np.sum(edge_cost * x * x)),
        feasible=resid < 1e-3,
        method="backpressure",
    )

from __future__ import annotations

from time import perf_counter

import numpy as np

try:
    import cvxpy as cp
    _HAVE_CVXPY = True
except Exception:
    _HAVE_CVXPY = False


def conic_routing_check(cost, cap, X_p, H, cap_tol=1e-6):
    if not _HAVE_CVXPY:
        return None, "unresolved", 0.0
    K, m = X_p.shape
    beta = H.shape[1]
    t0 = perf_counter()
    A = cp.Variable((beta, K)) if beta else None
    XT = X_p.T + H @ A if beta else cp.Constant(X_p.T)
    S = cp.Variable((m, K))
    xf = cp.reshape(XT, (m * K,), order="F")
    sf = cp.reshape(S, (m * K,), order="F")
    cons = [cp.SOC(sf, cp.vstack([xf, np.full(m * K, cost.smooth_eps)]), axis=0)]
    load = cp.sum(S, axis=1)
    cons.append(load <= cap)
    W = cost.commodity_linear.T if cost.commodity_linear is not None else np.zeros((m, K))
    obj = (0.5 * cp.sum(cp.multiply(cost.q, cp.square(load))) + cost.d @ load
           + cp.sum(cp.multiply(W, S)) + 0.5 * cost.commodity_ridge * cp.sum_squares(xf))
    prob = cp.Problem(cp.Minimize(obj), cons)
    attempts = [
        dict(solver=cp.CLARABEL),
        dict(solver=cp.CLARABEL, max_iter=1000, static_regularization_constant=1e-7,
             tol_feas=1e-7, tol_gap_abs=1e-7, tol_gap_rel=1e-7),
        dict(solver=cp.SCS, eps_abs=1e-9, eps_rel=1e-9, max_iters=200000),
    ]
    for kw in attempts:
        try:
            prob.solve(**kw)
        except cp.error.SolverError:
            continue
        if prob.status == "infeasible":
            return None, "infeasible", perf_counter() - t0
        if prob.status in ("optimal", "optimal_inaccurate"):
            X = np.asarray(XT.value, float).T
            smooth = np.sum(np.sqrt(X ** 2 + cost.smooth_eps ** 2), axis=0)
            if np.all(smooth <= cap * (1.0 + cap_tol) + cap_tol):
                return X, "optimal", perf_counter() - t0
    return None, "unresolved", perf_counter() - t0

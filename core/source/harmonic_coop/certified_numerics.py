"""Hardened numerical certificates for HARMONIC-COOP.

Replaces the two directionally-unsafe numerical operations in
``dynamic_offloading.py``:

  * ``_certified_assignment_lp_bound``       -- used ``linprog(...).fun`` (the
    PRIMAL objective) as a lower bound.  A primal feasible value upper-bounds
    the LP optimum, so an inexact primal value can lie above the true bound and
    prune a placement that should have survived.
  * ``_certified_absolute_capacity_feasible`` -- treated every unsuccessful
    solver status as proof of infeasibility, with no certificate.

Design principle
----------------
Both LPs are rewritten with EVERY variable in a finite box.  For a boxed LP

    min c'x  s.t.  A x <= b,  E x = d,  l <= x <= u   (l, u finite)

the Lagrangian dual function

    D(lam, nu) = -lam'b - nu'd + sum_i min{ r_i l_i , r_i u_i },
    r = c + A'lam + E'nu

is FINITE for every lam >= 0 and every free nu, and satisfies D <= p* by weak
duality unconditionally.  There is therefore no dual-feasibility condition to
verify and no multiplier repair loop: we clip lam at zero and evaluate D with a
PROVED double-precision forward rounding-error correction (see
``rigorous_dual``).  No extended-precision arithmetic and no heuristic margin
are used.

Scope of the boxes
------------------
For the ASSIGNMENT relaxation the boxes remove no feasible point, so p* is
unchanged.

For the ELASTIC CAPACITY relaxation the requirement is weaker and the claim is
correspondingly weaker: the boxes need only contain every ZERO-SLACK feasible
point.  Positive-slack elastic solutions may be excluded, so the boxed elastic
optimum can differ from the unboxed one.  This is conservative for the intended
use -- excluding them can only RAISE the elastic optimum, and pruning occurs
only when a certified lower bound on that optimum is strictly positive.

Every routine returns a value that is valid even if the LP solver returns a
badly inaccurate multiplier, an early-terminated solution, or garbage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from .rigorous_dual import (dual_value_with_error, dual_value_exact,
                            certified_sigma_min, norm2_up, _up)




@dataclass(frozen=True)
class DualCertificate:
    """Result of a verified dual evaluation."""

    value: float
    primal: float | None
    gap: float | None
    status: str
    rounding_error: float = 0.0





def boxed_lp_dual_bound(c, A_ub, b_ub, A_eq, b_eq, lo, hi, safety=0.0):
    """Verified lower bound on ``min c'x`` over a fully boxed LP.

    ``lo`` and ``hi`` must be finite.  Returns a :class:`DualCertificate`.
    The returned value is a valid lower bound for ANY multiplier, so solver
    inaccuracy degrades tightness but never validity.
    """
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("boxed_lp_dual_bound requires finite variable bounds")
    if safety < 0.0:
        raise ValueError("safety margin must be non-negative: a negative value "
                         "would RAISE the reported lower bound and is unsafe")

    res = linprog(
        c,
        A_ub=A_ub, b_ub=b_ub,
        A_eq=A_eq, b_eq=b_eq,
        bounds=list(zip(lo, hi)),
        method="highs",
    )
    if not res.success:


        cert0, _, _ = dual_value_with_error(
            c, A_ub, b_ub, A_eq, b_eq, lo, hi, np.zeros(0), np.zeros(0))
        return DualCertificate(cert0, None, None, "solver_failure")


    lam = np.maximum(-np.asarray(res.ineqlin.marginals, float), 0.0) \
        if A_ub is not None else np.zeros(0)
    nu = -np.asarray(res.eqlin.marginals, float) \
        if A_eq is not None else np.zeros(0)



    value, computed, err = dual_value_with_error(
        c, A_ub, b_ub, A_eq, b_eq, lo, hi, lam, nu)
    if safety:
        value -= safety * (1.0 + abs(value))
    primal = float(res.fun)
    return DualCertificate(value, primal, primal - value, "verified",
                           rounding_error=err)





def verified_assignment_bound(g, q, task_work, residual, allowed,
                              lam_tau, fixed_cost=0.0, fixed_tail=0.0,
                              safety=0.0):
    """Verified lower bound for ``_certified_assignment_lp_bound``.

    Box justification: ``y in [0,1]`` is the original bound.  The tail epigraph
    variable satisfies ``t <= Tmax`` at some optimum, where ``Tmax`` is the
    largest cached tail response over eligible pairs, because ``lam_tau > 0``
    drives ``t`` down to the binding epigraph row.  Adding that box therefore
    leaves the optimum unchanged.
    """
    tasks = sorted(allowed)
    cols = [(k, int(j)) for k in tasks for j in allowed[k]]
    if not cols:


        tail = float(np.nextafter(lam_tau * fixed_tail, -np.inf))
        v = float(np.nextafter(fixed_cost + tail, -np.inf))
        return DualCertificate(v, fixed_cost + lam_tau * fixed_tail, 0.0, "trivial")

    n_y = len(cols)
    servers = sorted({j for _, j in cols})
    row_of = {k: i for i, k in enumerate(tasks)}

    c = np.zeros(n_y + 1)
    c[:n_y] = [g[k, j] for k, j in cols]
    c[n_y] = lam_tau

    A_eq = np.zeros((len(tasks), n_y + 1))
    for col, (k, _) in enumerate(cols):
        A_eq[row_of[k], col] = 1.0
    b_eq = np.ones(len(tasks))

    rows, rhs = [], []
    for j in servers:
        r = np.zeros(n_y + 1)
        for col, (k, jj) in enumerate(cols):
            if jj == j:
                r[col] = task_work[k]
        rows.append(r); rhs.append(max(float(residual[j]), 0.0))
    for k in tasks:
        r = np.zeros(n_y + 1)
        for col, (kk, j) in enumerate(cols):
            if kk == k:
                r[col] = q[k, j]
        r[n_y] = -1.0
        rows.append(r); rhs.append(0.0)
    r = np.zeros(n_y + 1); r[n_y] = -1.0
    rows.append(r); rhs.append(-float(fixed_tail))

    t_max = max([float(fixed_tail)] + [float(q[k, j]) for k, j in cols])
    lo = np.concatenate([np.zeros(n_y), [0.0]])
    hi = np.concatenate([np.ones(n_y), [t_max]])

    cert = boxed_lp_dual_bound(c, np.vstack(rows), np.asarray(rhs, float),
                               A_eq, b_eq, lo, hi, safety=safety)


    value = float(np.nextafter(fixed_cost + cert.value, -np.inf))
    return DualCertificate(value,
                           None if cert.primal is None else fixed_cost + cert.primal,
                           cert.gap, cert.status,
                           rounding_error=cert.rounding_error)





def verified_capacity_infeasible(Xp_sel, H, cap, safety=0.0):
    """Certified infeasibility test for the absolute-capacity relaxation.

    Solves the ELASTIC problem  ``min sum_e s_e``  subject to
    ``z_ke >= |xp_ke + H_e alpha_k|`` and ``sum_k z_ke <= C_e + s_e``.
    A VERIFIED dual value strictly greater than zero proves the original
    relaxation is infeasible, hence the smoothed-capacity routing problem is
    infeasible and the placement may be pruned.

    Any other outcome -- solver failure, unknown status, verified value <= 0 --
    returns ``False``: the placement is retained.

    Box justification: the boxes need only contain every ZERO-SLACK feasible
    point, not every positive-slack elastic solution -- excluding the latter can
    only raise the elastic optimum, which is conservative for an infeasibility
    test.  Every zero-slack feasible route obeys ``sum_k |x_ke| <= C_e W``, so
    ``||x_k||_2 <= ||CW||_2``.  Since ``alpha_k = H^T (x_k - x_{p,k})`` and H has
    orthonormal columns, ``||alpha_k||_inf <= ||CW||_2 + ||x_{p,k}||_2``.
    Likewise ``0 <= z_ke <= C_e W`` and ``0 <= s_e <= sum_k |xp_ke| + bound``.
    """
    Xp = np.asarray(Xp_sel, float)
    H = np.asarray(H, float)
    cap = np.asarray(cap, float)
    K, m = Xp.shape
    beta = H.shape[1] if H.ndim == 2 and H.size else 0


    if np.all(np.abs(Xp).sum(0) <= cap + 1e-12):
        return False, DualCertificate(0.0, 0.0, 0.0, "trivial")

    n_a, n_z, n_s = K * beta, K * m, m
    n = n_a + n_z + n_s
    c = np.zeros(n); c[n_a + n_z:] = 1.0

    rows, rhs = [], []
    for k in range(K):
        for e in range(m):
            zc = n_a + k * m + e
            rp = np.zeros(n)
            if beta:
                rp[k * beta:(k + 1) * beta] = H[e]
            rp[zc] = -1.0
            rows.append(rp); rhs.append(-Xp[k, e])
            rn = np.zeros(n)
            if beta:
                rn[k * beta:(k + 1) * beta] = -H[e]
            rn[zc] = -1.0
            rows.append(rn); rhs.append(Xp[k, e])
    for e in range(m):
        r = np.zeros(n)
        for k in range(K):
            r[n_a + k * m + e] = 1.0
        r[n_a + n_z + e] = -1.0
        rows.append(r); rhs.append(cap[e])




    cap_norm = norm2_up(cap)
    if beta:


        sigma_min = certified_sigma_min(H)
        if not np.isfinite(sigma_min) or sigma_min <= 0.0:
            return False, DualCertificate(0.0, None, None, "solver_failure")
        a_bnd = np.concatenate([
            np.full(beta, float(_up(_up(cap_norm + norm2_up(Xp[k])) / sigma_min)))
            for k in range(K)
        ])
    else:
        a_bnd = np.zeros(0)
    z_bnd = np.tile(np.maximum(cap, 0.0), K) + np.abs(Xp).reshape(-1)
    s_bnd = np.abs(Xp).sum(0) + cap

    lo = np.concatenate([-a_bnd, np.zeros(n_z), np.zeros(n_s)])
    hi = np.concatenate([a_bnd, z_bnd, s_bnd])

    cert = boxed_lp_dual_bound(c, np.vstack(rows), np.asarray(rhs, float),
                               None, None, lo, hi, safety=safety)
    return (cert.status == "verified" and cert.value > 0.0), cert

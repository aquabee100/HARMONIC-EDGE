"""Rigorous evaluation of boxed-LP Lagrangian dual bounds.

Returns a value that provably does not exceed the exact-arithmetic dual
objective for the given (floating-point) LP data.

Correctness note
----------------
An earlier revision bounded the error of a summation by ``gamma_k * |result|``.
That is INVALID: under cancellation the computed result can be tiny while the
operand magnitudes -- which govern the rounding error -- are enormous.  Every
summation bound below is expressed in terms of OPERAND magnitudes.

No heuristic inflation factors are used.  Two rigorous primitives do the work:

1. ``gamma_n = n u / (1 - n u)``, ``u = 2^-53``.  For any evaluation order,
   ``|fl(a.b) - a.b| <= gamma_n * sum_i |a_i||b_i|``  (Higham, Thm 3.1).

2. For a sum of NONNEGATIVE terms there is no cancellation, so the computed
   value underestimates the exact one by at most a factor ``(1 - gamma_n)``.
   Dividing by ``(1 - gamma_n)`` gives a rigorous UPPER bound on a magnitude
   sum, with no fudge constant.

Products whose exact value must be bounded below are rounded outward with
``np.nextafter``, which is rigorous for a single correctly-rounded operation.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

_U = 2.0 ** -53





_ETA = 2.0 ** -1074


def _gamma(n: int) -> float:
    """gamma_n = n u / (1 - n u), rounded up."""
    if n <= 0:
        return 0.0
    nu = n * _U
    if nu >= 0.5:
        raise ValueError(f"length {n} exceeds the range of the gamma_n bound")
    return float(np.nextafter(nu / (1.0 - nu), np.inf))


def _up(x):
    return np.nextafter(x, np.inf)


def _down(x):
    return np.nextafter(x, -np.inf)


def _magsum_up(a, b):
    """Rigorous upper bound on ``sum_i |a_i| |b_i|``."""
    a = np.abs(np.asarray(a, float))
    b = np.abs(np.asarray(b, float))
    n = a.size
    if n == 0:
        return 0.0
    return float(_up(float(a @ b) / (1.0 - _gamma(n)) + n * _ETA))



def _magmatvec_up(M, v):
    """Rigorous componentwise upper bound on ``|M| @ |v|``."""
    M = np.abs(np.asarray(M, float))
    v = np.abs(np.asarray(v, float))
    if M.size == 0 or v.size == 0:
        return np.zeros(M.shape[0] if M.ndim == 2 else 0)
    return _up((M @ v) / (1.0 - _gamma(v.size)) + v.size * _ETA)



def norm2_up(v):
    """Rigorous upper bound on ``||v||_2``."""
    v = np.asarray(v, float)
    if v.size == 0:
        return 0.0
    return float(_up(np.sqrt(_magsum_up(v, v))))


def sum_up(values):
    """Rigorous upper bound on a sum of NONNEGATIVE floats."""
    values = np.asarray(values, float)
    n = values.size
    if n == 0:
        return 0.0
    return float(_up(float(np.sum(values)) / (1.0 - _gamma(n)) + n * _ETA))


def dot_err(n, magnitude_upper):
    """Error bound for a SIGNED inner product of length ``n``.

    ``|fl(a.b) - a.b| <= gamma_n * S_up + n * eta``.

    The additive ``n*eta`` term must be added HERE, not folded inside the
    magnitude bound: multiplying it by ``gamma_n`` reduces it by a factor of
    ~1e-14 and it ceases to cover a signed dot product whose individual exact
    products underflow to zero.
    """
    return _up(_gamma(n) * np.asarray(magnitude_upper, float) + n * _ETA)


def sum_err(p, magnitude_upper):
    """Error bound for a SIGNED sum of ``p`` operands."""
    return _up(_gamma(max(p - 1, 1)) * np.asarray(magnitude_upper, float) + p * _ETA)


def dual_value_with_error(c, A_ub, b_ub, A_eq, b_eq, lo, hi, lam, nu):
    """Certified lower bound on ``D(lam, nu)``.

    ``D(lam, nu) = -lam'b - nu'd + sum_i min{r_i l_i, r_i u_i}``,
    ``r = c + A'lam + E'nu``, valid for every ``lam >= 0`` and every ``nu``.

    Returns ``(certified_lower_bound, computed_value, error_bound)``.
    """
    c = np.asarray(c, float)
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    n = c.size





    for arr in (c, lo, hi, lam, nu, b_ub, b_eq, A_ub, A_eq):
        if arr is None:
            continue
        a = np.asarray(arr, float)
        if a.size and not np.all(np.isfinite(a)):
            return -np.inf, float("nan"), np.inf


    parts = [c]
    part_err = [np.zeros(n)]
    _err_ctx = np.errstate(over="ignore", invalid="ignore", divide="ignore")
    _err_ctx.__enter__()

    if A_ub is not None and np.size(lam):
        AT = np.asarray(A_ub, float).T
        parts.append(AT @ np.asarray(lam, float))
        part_err.append(dot_err(np.size(lam), _magmatvec_up(AT, lam)))
    if A_eq is not None and np.size(nu):
        ET = np.asarray(A_eq, float).T
        parts.append(ET @ np.asarray(nu, float))
        part_err.append(dot_err(np.size(nu), _magmatvec_up(ET, nu)))

    r_hat = np.zeros(n)
    operand_mag = np.zeros(n)
    for p in parts:
        r_hat = r_hat + p
        operand_mag = _up(operand_mag + np.abs(p))

    r_err = sum_err(len(parts), operand_mag)
    for e in part_err:
        r_err = _up(r_err + e)

    if not (np.all(np.isfinite(r_hat)) and np.all(np.isfinite(r_err))):
        _err_ctx.__exit__(None, None, None)
        return -np.inf, float("nan"), np.inf

    r_lo = _down(r_hat - r_err)
    r_hi = _up(r_hat + r_err)
    if not (np.all(np.isfinite(r_lo)) and np.all(np.isfinite(r_hi))):
        _err_ctx.__exit__(None, None, None)
        return -np.inf, float("nan"), np.inf




    beta = np.min(np.stack([
        _down(r_lo * lo), _down(r_lo * hi),
        _down(r_hi * lo), _down(r_hi * hi),
    ]), axis=0)

    if not np.all(np.isfinite(beta)):
        _err_ctx.__exit__(None, None, None)
        return -np.inf, float("nan"), np.inf

    box = float(np.sum(beta))
    box_err = float(sum_err(n, _magsum_up(beta, np.ones(n))))


    lin = 0.0
    lin_err = 0.0
    mags = [abs(box)]
    if A_ub is not None and np.size(lam):
        q = float(np.asarray(lam, float) @ np.asarray(b_ub, float))
        lin -= q
        lin_err = _up(lin_err + dot_err(np.size(lam), _magsum_up(lam, b_ub)))
        mags.append(abs(q))
    if A_eq is not None and np.size(nu):
        q = float(np.asarray(nu, float) @ np.asarray(b_eq, float))
        lin -= q
        lin_err = _up(lin_err + dot_err(np.size(nu), _magsum_up(nu, b_eq)))
        mags.append(abs(q))

    total = box + lin
    comb_err = float(sum_err(len(mags), sum_up(mags)))

    err = sum_up([box_err, float(lin_err), comb_err])
    _err_ctx.__exit__(None, None, None)
    if not (np.isfinite(total) and np.isfinite(err)):
        return -np.inf, float(total), float(err)
    value = float(_down(total - err))
    if not np.isfinite(value):
        return -np.inf, float(total), float(err)
    return value, float(total), err


def dual_value_exact(c, A_ub, b_ub, A_eq, b_eq, lo, hi, lam, nu):
    """Exact rational evaluation of ``D(lam, nu)``.

    IEEE doubles are dyadic rationals, so this is the exact dual value for the
    given float data.  Slower; for verification rather than the search loop.
    """
    F = Fraction

    def vec(x):
        return [F(float(v)) for v in np.asarray(x, float).ravel()]

    cF, loF, hiF = vec(c), vec(lo), vec(hi)
    r = list(cF)
    for M, mult in ((A_ub, lam), (A_eq, nu)):
        if M is None or not np.size(mult):
            continue
        M = np.asarray(M, float)
        mF = vec(mult)
        for row, col in zip(*np.nonzero(M)):
            r[col] += F(float(M[row, col])) * mF[row]

    total = F(0)
    for i in range(len(cF)):
        total += min(r[i] * loF[i], r[i] * hiF[i])
    if A_ub is not None and np.size(lam):
        total -= sum(a * b for a, b in zip(vec(lam), vec(b_ub)))
    if A_eq is not None and np.size(nu):
        total -= sum(a * b for a, b in zip(vec(nu), vec(b_eq)))

    approx = float(total)
    while F(approx) > total:
        approx = float(np.nextafter(approx, -np.inf))
    return approx


def certified_sigma_min(H):
    """Rigorous lower bound on ``sigma_min(H)`` via Gershgorin on ``H'H``.

    Bounds the error in forming the Gram matrix, then applies Gershgorin to the
    resulting interval matrix.  Replaces the empirical ``0.99 * sigma_min``
    factor with a proof for the floating-point matrix actually in use.
    """
    H = np.asarray(H, float)
    if H.ndim != 2 or H.shape[1] == 0:
        return 0.0
    if not np.all(np.isfinite(H)):
        return 0.0
    m = H.shape[0]
    G = H.T @ H
    if not np.all(np.isfinite(G)):
        return 0.0
    E = dot_err(m, _up((np.abs(H).T @ np.abs(H)) / (1.0 - _gamma(m)) + m * _ETA))

    diag_lo = _down(np.diag(G) - np.diag(E))
    off = _up(np.abs(G) + E)
    np.fill_diagonal(off, 0.0)



    ones = np.ones(off.shape[1])
    radius = np.array([_magsum_up(row, ones) for row in off])

    lam_min = float(np.min(_down(diag_lo - radius)))
    if not np.isfinite(lam_min) or lam_min <= 0.0:
        return 0.0
    return float(_down(np.sqrt(lam_min)))

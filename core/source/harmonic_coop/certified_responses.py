"""Certified evaluation of the primitive task--server dual responses.

These are the coefficients ``g_kj`` and ``q_kj`` that feed the assignment
relaxation, the separable response, and the calendar response. Verifying the
boxed LP arithmetic does not make the assignment bound trustworthy if its
coefficients are themselves only safety-corrected: an overestimated ``g_kj``
propagates straight through a perfectly verified solve.

Key observation
---------------
The optimizer that *finds* the multiplier ``y`` need not be certified. Weak
duality holds for every ``y``, so it suffices that the final evaluated
expression be computed conservatively. Each routine below therefore accepts
whatever ``y`` the existing pseudoinverse or L-BFGS-B step produced and returns
a rigorous lower bound on the dual value at that ``y``.

Three response forms are covered:

  quadratic          D(y) = -1/4 sum_e (A'y)_e^2 / w_e  -  y'r
  quadratic-L1       D(y) = -( y'r + sum_e [|(A'y)_e| - c_e]_+^2 / (4 w_e) )
  weighted L1        D(y) = r'y   subject to  |A'y| <= c

All directed rounding uses the primitives in :mod:`rigorous_dual`, so the
returned values carry the same proved treatment of cancellation, subnormals,
and overflow.
"""

from __future__ import annotations

import numpy as np

from dataclasses import dataclass

from .rigorous_dual import _down, _up, _magmatvec_up, _magsum_up, dot_err, sum_up


@dataclass(frozen=True)
class CertifiedResponse:
    """A certified primitive response and the metadata a bound audit needs."""

    value: float
    raw_value: float
    multiplier_l1: float
    residual_allowance: float
    status: str


def residual_corrected(raw, multiplier_l1, delta_inf):
    """Apply the equality-residual allowance to a dual response.

    The primitive duals lower-bound optimisation over the EXACT equality set
    ``Ax = r``.  The canonical response is accepted under a tolerance
    ``|Ax - r|_inf <= delta``, so a returned route is not automatically covered.
    For any multiplier ``y``,

        R(r + d; y) = R(r; y) - d'y  >=  R(r; y) - ||y||_1 ||d||_inf,

    so subtracting ``||y||_1 * delta_inf`` restores validity for every route
    inside the acceptance tolerance.
    """
    if not np.isfinite(delta_inf) or delta_inf < 0.0:
        raise ValueError(
            "equality_tolerance must be finite and non-negative: a negative "
            "value reverses the correction and RAISES the reported bound"
        )
    if not np.isfinite(multiplier_l1) or multiplier_l1 < 0.0:
        raise ValueError(
            "multiplier_l1 must be finite and non-negative: a negative norm "
            "reverses the allowance and RAISES the reported bound"
        )
    if not (np.isfinite(raw) and np.isfinite(multiplier_l1)):
        return -np.inf, np.inf
    if delta_inf == 0.0 or multiplier_l1 == 0.0:


        return float(raw), 0.0
    allowance = float(_up(multiplier_l1 * delta_inf))
    return float(_down(raw - allowance)), allowance


def _l1_upper(y):
    """Upper bound on ``||y||_1``.

    An exactly zero multiplier has norm exactly zero.  ``sum_up`` carries a
    general underflow allowance, so without this branch a zero multiplier would
    record a subnormal residual allowance -- the same exact-zero asymmetry
    already corrected in :func:`residual_corrected`.
    """
    y = np.asarray(y, float)
    if y.size == 0 or np.all(y == 0.0):
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        return float(sum_up(np.abs(y)))


def _residual_interval(A, y):
    """Interval for ``z = A' y`` with a proved error bound.

    Returns ``(z_hat, z_err)``; the exact residual lies in
    ``[z_hat - z_err, z_hat + z_err]``.
    """
    AT = np.asarray(A, float).T
    y = np.asarray(y, float)
    z = AT @ y
    err = dot_err(y.size, _magmatvec_up(AT, y))
    return z, np.asarray(err, float)


def _abs_upper(z_hat, z_err):
    """Upper bound on ``|z|`` given the interval ``z_hat +/- z_err``."""
    return _up(np.abs(z_hat) + z_err)


def _linear_upper(y, r):
    """Upper bound on the exact value of ``y' r``."""
    y = np.asarray(y, float)
    r = np.asarray(r, float)
    if y.size == 0:
        return 0.0
    return float(_up(float(y @ r) + float(dot_err(y.size, _magsum_up(y, r)))))


def certified_quadratic_dual(A, r, w, y, equality_tolerance=0.0):
    """Lower bound on ``-1/4 sum_e (A'y)_e^2 / w_e - y'r``.

    Both subtracted terms are bounded ABOVE, then the combination is rounded
    down. ``w`` must be strictly positive.
    """
    if not np.isfinite(equality_tolerance) or equality_tolerance < 0.0:
        raise ValueError("equality_tolerance must be finite and non-negative")
    w = np.asarray(w, float).reshape(-1)
    if np.any(w <= 0) or not np.all(np.isfinite(w)):
        return CertifiedResponse(-np.inf, -np.inf, np.inf, np.inf, 'degenerate')
    if not (np.all(np.isfinite(np.asarray(A, float)))
            and np.all(np.isfinite(np.asarray(r, float)))
            and np.all(np.isfinite(np.asarray(y, float)))):
        return CertifiedResponse(-np.inf, -np.inf, np.inf, np.inf, 'degenerate')

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z_hat, z_err = _residual_interval(A, y)
        if not (np.all(np.isfinite(z_hat)) and np.all(np.isfinite(z_err))):
            return CertifiedResponse(-np.inf, -np.inf, np.inf, np.inf, 'degenerate')
        z_abs = _abs_upper(z_hat, z_err)
        terms = _up(_up(z_abs * z_abs) / w)
        if not np.all(np.isfinite(terms)):
            return CertifiedResponse(-np.inf, -np.inf, np.inf, np.inf, 'degenerate')
        quad_up = sum_up(terms)
        lin_up = _linear_upper(y, r)
        raw = float(_down(-_down(0.25 * quad_up) - lin_up))
    if not np.isfinite(raw):
        return CertifiedResponse(-np.inf, raw, np.inf, np.inf, "nonfinite")
    nrm = _l1_upper(y)
    if not np.isfinite(nrm):


        return CertifiedResponse(-np.inf, raw, np.inf, np.inf, "nonfinite")
    value, allowance = residual_corrected(raw, nrm, float(equality_tolerance))
    return CertifiedResponse(value, raw, nrm, allowance, "certified")


def certified_quadratic_l1_dual(A, r, w, c, y, equality_tolerance=0.0):
    """Lower bound on ``-( y'r + sum_e [|(A'y)_e| - c_e]_+^2 / (4 w_e) )``."""
    if not np.isfinite(equality_tolerance) or equality_tolerance < 0.0:
        raise ValueError("equality_tolerance must be finite and non-negative")
    w = np.asarray(w, float).reshape(-1)
    c = np.asarray(c, float).reshape(-1)
    if (np.any(w <= 0) or np.any(c < 0)
            or not np.all(np.isfinite(w)) or not np.all(np.isfinite(c))):
        return CertifiedResponse(-np.inf, -np.inf, np.inf, np.inf, 'degenerate')
    if not (np.all(np.isfinite(np.asarray(A, float)))
            and np.all(np.isfinite(np.asarray(r, float)))
            and np.all(np.isfinite(np.asarray(y, float)))):
        return CertifiedResponse(-np.inf, -np.inf, np.inf, np.inf, 'degenerate')

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z_hat, z_err = _residual_interval(A, y)
        if not (np.all(np.isfinite(z_hat)) and np.all(np.isfinite(z_err))):
            return CertifiedResponse(-np.inf, -np.inf, np.inf, np.inf, 'degenerate')

        excess = np.maximum(_up(_abs_upper(z_hat, z_err) - c), 0.0)
        terms = _up(_up(excess * excess) / _down(4.0 * w))
        if not np.all(np.isfinite(terms)):
            return CertifiedResponse(-np.inf, -np.inf, np.inf, np.inf, 'degenerate')
        penalty_up = sum_up(terms)
        lin_up = _linear_upper(y, r)
        raw = float(_down(-_up(lin_up + penalty_up)))
    if not np.isfinite(raw):
        return CertifiedResponse(-np.inf, raw, np.inf, np.inf, "nonfinite")
    nrm = _l1_upper(y)
    if not np.isfinite(nrm):


        return CertifiedResponse(-np.inf, raw, np.inf, np.inf, "nonfinite")
    value, allowance = residual_corrected(raw, nrm, float(equality_tolerance))
    return CertifiedResponse(value, raw, nrm, allowance, "certified")


def certified_l1_dual(A, r, c, y, equality_tolerance=0.0):
    """Lower bound on ``min_x sum_e c_e |x_e|`` s.t. ``Ax = r``.

    The dual is ``max_y r'y`` subject to ``|A'y| <= c``. Feasibility is checked
    on the INTERVAL for ``A'y``, so a multiplier accepted here is dual feasible
    in exact arithmetic. An infeasible candidate is conservatively rescaled by a
    downward-rounded factor rather than rejected.
    """
    if not np.isfinite(equality_tolerance) or equality_tolerance < 0.0:
        raise ValueError("equality_tolerance must be finite and non-negative")
    c = np.asarray(c, float).reshape(-1)
    if np.any(c < 0) or not np.all(np.isfinite(c)):
        return CertifiedResponse(0.0, 0.0, 0.0, 0.0, 'degenerate')
    if not (np.all(np.isfinite(np.asarray(A, float)))
            and np.all(np.isfinite(np.asarray(r, float)))
            and np.all(np.isfinite(np.asarray(y, float)))):
        return CertifiedResponse(0.0, 0.0, 0.0, 0.0, 'degenerate')

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z_hat, z_err = _residual_interval(A, y)
        if not (np.all(np.isfinite(z_hat)) and np.all(np.isfinite(z_err))):
            return CertifiedResponse(0.0, 0.0, 0.0, 0.0, 'degenerate')
        z_abs = _abs_upper(z_hat, z_err)






        y_s = None
        scale = 1.0
        for _ in range(8):
            z_hat_i, z_err_i = _residual_interval(A, np.asarray(y, float) * scale)
            z_abs_i = _abs_upper(z_hat_i, z_err_i)
            if not np.all(np.isfinite(z_abs_i)):
                break
            if np.all(z_abs_i <= c):
                y_s = np.asarray(y, float) * scale
                break
            active = z_abs_i > 0.0
            if not np.any(active):
                break
            ratio = float(np.min(_down(c[active] / z_abs_i[active])))
            if not np.isfinite(ratio) or ratio <= 0.0:
                break


            scale = float(_down(scale * ratio * (1.0 - 1e-10)))
            if scale <= 0.0:
                break
        if y_s is None:
            return CertifiedResponse(0.0, 0.0, 0.0, 0.0, 'degenerate')


        val = float(np.asarray(r, float) @ y_s)
        err = float(dot_err(y_s.size, _magsum_up(r, y_s)))
        raw = float(_down(val - err))
    if not np.isfinite(raw):
        return CertifiedResponse(0.0, raw, np.inf, np.inf, "nonfinite")
    nrm = _l1_upper(y_s)
    if not np.isfinite(nrm):

        return CertifiedResponse(0.0, raw, np.inf, np.inf, "nonfinite")
    value, allowance = residual_corrected(raw, nrm, float(equality_tolerance))
    return CertifiedResponse(max(0.0, value), raw, nrm, allowance, "certified")

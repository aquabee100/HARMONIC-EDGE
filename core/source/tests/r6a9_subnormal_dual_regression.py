"""Regression exposing the remaining subnormal signed-dot error in R6-A9."""
import numpy as np

from harmonic_coop.rigorous_dual import (
    _ETA,
    dual_value_exact,
    dual_value_with_error,
)


def test_signed_dot_underflow_cannot_create_positive_bound_on_zero_optimum_lp():
    """The current evaluator returns a positive bound although p*=0.

    The single boxed variable is fixed at x=-2**1000.  All 50 inequalities are
    exactly tight: eta*x = -2**-74.  The primal objective is identically zero,
    so the boxed LP optimum is exactly zero.

    With lambda_i=1/2, every exact product eta/2 in A.T@lambda underflows to
    zero before accumulation.  The current error formula multiplies the
    magnitude upper bound by gamma_n but omits the required additive n*eta
    signed-dot term.  It therefore reports a strictly positive lower bound.
    """
    m = 50
    x = -float(2.0**1000)
    c = np.array([0.0])
    A_ub = np.full((m, 1), _ETA)
    b_ub = np.full(m, -float(2.0**-74))
    lo = hi = np.array([x])
    lam = np.full(m, 0.5)

    certified, _, _ = dual_value_with_error(
        c, A_ub, b_ub, None, None, lo, hi, lam, np.empty(0)
    )
    exact_dual = dual_value_exact(
        c, A_ub, b_ub, None, None, lo, hi, lam, np.empty(0)
    )
    primal_optimum = 0.0

    assert exact_dual == 0.0
    assert certified <= primal_optimum, (
        f"unsafe lower bound: certified={certified!r} > p*={primal_optimum!r}"
    )

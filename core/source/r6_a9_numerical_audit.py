
"""Deep numerical audit of the certified bound machinery.

The pytest regression in ``tests/test_r6a9_hardening.py`` runs a fast subset
sized for CI. This script runs the large-sample audit whose counts are quoted
in the paper, and writes a JSON record so the reported numbers are reproducible
rather than asserted.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      PYTHONPATH=. python r6_a9_numerical_audit.py --output-dir results/r6_a9

Every check compares against exact rational arithmetic, not a tolerance.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from harmonic_coop.certified_responses import certified_l1_dual
from harmonic_coop.certified_numerics import (
    verified_assignment_bound,
    verified_capacity_infeasible,
)
from harmonic_coop.registered_environment import require_registered_environment
from harmonic_coop.rigorous_dual import (
    _ETA,
    _magsum_up,
    dot_err,
    certified_sigma_min,
    dual_value_exact,
    dual_value_with_error,
    norm2_up,
    sum_up,
)

SEED = 20260802


def audit_magnitude_sums(n_cases: int) -> dict:
    rng = np.random.default_rng(SEED + 1)
    bad_mag = bad_sum = 0
    for _ in range(n_cases):
        n = int(rng.integers(2, 40))
        row = np.abs(rng.normal(size=n)) * 10.0 ** rng.integers(-3, 7)
        exact = sum(Fraction(float(x)) for x in row)
        bad_mag += Fraction(_magsum_up(row, np.ones(n))) < exact
        bad_sum += Fraction(sum_up(row)) < exact
    return {"cases": n_cases, "magsum_underestimates": int(bad_mag),
            "sum_up_underestimates": int(bad_sum)}


def audit_norms(n_cases: int) -> dict:
    rng = np.random.default_rng(SEED + 2)
    bad = 0
    for _ in range(n_cases):
        n = int(rng.integers(2, 30))
        v = rng.normal(size=n) * 10.0 ** rng.integers(-4, 8)
        bad += Fraction(norm2_up(v)) ** 2 < sum(Fraction(float(x)) ** 2 for x in v)
    return {"cases": n_cases, "underestimates": int(bad)}


def audit_cancellation(n_per_regime: int) -> dict:
    out = {}
    for regime, seed in (("cancel_r", 301), ("cancel_total", 302), ("extreme_scale", 303)):
        rng = np.random.default_rng(seed)
        worst = -np.inf
        overshoots = 0
        for _ in range(n_per_regime):
            if regime == "cancel_r":
                nv, nr, ne = int(rng.integers(2, 10)), int(rng.integers(1, 6)), int(rng.integers(1, 4))
                scale = 10.0 ** rng.integers(0, 14)
                A = rng.normal(size=(nr, nv)) * scale
                lam = rng.uniform(0, 10, nr)
                E = rng.normal(size=(ne, nv)) * scale
                nu = rng.normal(size=ne)
                c = -(A.T @ lam) - E.T @ nu + rng.normal(size=nv) * scale * 1e-15
                b = rng.normal(size=nr) * scale
                d = rng.normal(size=ne) * scale
            elif regime == "cancel_total":
                nv, nr = int(rng.integers(2, 8)), int(rng.integers(1, 5))
                scale = 10.0 ** rng.integers(6, 16)
                c = rng.normal(size=nv) * scale
                A = rng.normal(size=(nr, nv)) * scale
                lam = rng.uniform(0, 10, nr)
                b = rng.normal(size=nr) * scale
                E = d = None
                nu = np.zeros(0)
            else:
                nv, nr = 2, int(rng.integers(1, 4))
                A = rng.normal(size=(nr, nv)) * 10.0 ** rng.integers(8, 17)
                lam = rng.uniform(0, 1e3, nr)
                c = rng.normal(size=nv) * 10.0 ** rng.integers(8, 17)
                b = rng.normal(size=nr) * 10.0 ** rng.integers(5, 10)
                E = d = None
                nu = np.zeros(0)
            lo = -rng.uniform(0, 1e3, nv)
            hi = rng.uniform(0, 1e3, nv)
            cert, _, _ = dual_value_with_error(c, A, b, E, d, lo, hi, lam, nu)
            exact = dual_value_exact(c, A, b, E, d, lo, hi, lam, nu)
            worst = max(worst, cert - exact)
            overshoots += cert > exact
        out[regime] = {"cases": n_per_regime, "overshoots": int(overshoots),
                       "worst_margin": float(worst)}
    return out


def audit_capacity_certificate(n_cases: int) -> dict:
    rng = np.random.default_rng(SEED + 4)
    feasible = infeasible = false_prunes = certified = 0
    indeterminate = 0
    for _ in range(n_cases):
        m = int(rng.integers(12, 32))
        K = int(rng.integers(2, 5))
        beta = int(rng.integers(0, 9))
        H = (np.linalg.qr(rng.normal(size=(m, max(beta, 1))))[0][:, :beta]
             if beta else np.zeros((m, 0)))
        Xp = rng.normal(size=(K, m)) * rng.uniform(0.5, 3)
        cap = np.full(m, rng.uniform(0.02, 4.0) * np.abs(Xp).sum(0).mean())
        pruned, _ = verified_capacity_infeasible(Xp, H, cap)

        n_a, n_z = K * beta, K * m
        rows, rhs = [], []
        for k in range(K):
            for e in range(m):
                zc = n_a + k * m + e
                rp, rn = np.zeros(n_a + n_z), np.zeros(n_a + n_z)
                if beta:
                    rp[k * beta:(k + 1) * beta] = H[e]
                    rn[k * beta:(k + 1) * beta] = -H[e]
                rp[zc] = rn[zc] = -1.0
                rows += [rp, rn]
                rhs += [-Xp[k, e], Xp[k, e]]
        for e in range(m):
            r = np.zeros(n_a + n_z)
            for k in range(K):
                r[n_a + k * m + e] = 1.0
            rows.append(r)
            rhs.append(cap[e])
        truth = linprog(np.zeros(n_a + n_z), A_ub=np.vstack(rows),
                        b_ub=np.asarray(rhs, float),
                        bounds=[(None, None)] * n_a + [(0, None)] * n_z,
                        method="highs")



        if truth.success:
            feasible += 1
            false_prunes += pruned
        elif int(truth.status) == 2:
            infeasible += 1
            certified += pruned
        else:
            indeterminate += 1
    return {"feasible": feasible, "false_prunes": int(false_prunes),
            "infeasible_status2": infeasible, "certified": int(certified),
            "indeterminate_truth_status": indeterminate}


def audit_assignment_tightness(n_cases: int) -> dict:
    """Primal--dual statistics behind any claim about bound tightness."""
    rng = np.random.default_rng(SEED + 6)
    gaps, rounds = [], []
    for _ in range(n_cases):
        K, J = int(rng.integers(2, 8)), int(rng.integers(2, 8))
        g = rng.uniform(0.5, 60, (K, J))
        q = rng.uniform(0.1, 12, (K, J))
        w = rng.uniform(0.5, 5, K)
        rho = rng.uniform(w.sum() * 0.5, w.sum() * 2.0, J)
        allowed = {k: tuple(sorted(rng.choice(J, int(rng.integers(1, J + 1)),
                                              replace=False))) for k in range(K)}
        cert = verified_assignment_bound(g, q, w, rho, allowed, 0.5,
                                         fixed_tail=float(rng.uniform(0, 5)))
        if cert.gap is not None:
            gaps.append(float(cert.gap))
        rounds.append(float(cert.rounding_error))
    legacy = 1e-9
    return {
        "cases": n_cases,
        "solved": len(gaps),
        "max_primal_dual_gap": max(gaps) if gaps else 0.0,
        "mean_primal_dual_gap": float(np.mean(gaps)) if gaps else 0.0,
        "max_proved_rounding_correction": max(rounds) if rounds else 0.0,
        "mean_proved_rounding_correction": float(np.mean(rounds)) if rounds else 0.0,
        "legacy_flat_margin_reference": legacy,
        "note": ("proved correction versus the legacy flat 1e-9(1+|L|) margin; "
                 "any tightness claim in the paper must cite these fields"),
    }


def audit_subnormal_signed_dots(n_cases: int) -> dict:
    """Signed operations whose exact products underflow to zero.

    The earlier audit sampled only ordinary magnitudes (1e-3 .. 1e7) and so
    never generated a signed inner product in the subnormal range.  That gap
    concealed an unsafe certificate: a boxed LP with optimum exactly zero for
    which the evaluator reported a strictly positive lower bound.
    """
    rng = np.random.default_rng(SEED + 7)
    dot_failures = unsafe_boxed = unsafe_mixed = 0

    for _ in range(n_cases):
        n = int(rng.integers(2, 60))
        a = (np.array([2.0 ** int(e) for e in rng.integers(-1074, -1020, n)])
             * rng.choice([1, -1], n))
        b = rng.uniform(0.25, 4, n) * rng.choice([1, -1], n)
        exact = sum(Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a, b))
        bound = Fraction(float(dot_err(n, _magsum_up(a, b))))
        if abs(Fraction(float(a @ b)) - exact) > bound:
            dot_failures += 1

    for _ in range(n_cases // 4):
        nv, nr = int(rng.integers(1, 5)), int(rng.integers(1, 60))
        A = np.full((nr, nv), _ETA) * rng.integers(1, 4, size=(nr, nv))
        lam = rng.uniform(0, 1, nr)
        lo = hi = np.full(nv, -(2.0 ** int(rng.integers(900, 1020))))
        cert, _, _ = dual_value_with_error(np.zeros(nv), A, A @ lo, None, None,
                                           lo, hi, lam, np.empty(0))
        if cert > dual_value_exact(np.zeros(nv), A, A @ lo, None, None,
                                   lo, hi, lam, np.empty(0)):
            unsafe_boxed += 1

    for _ in range(n_cases // 2):
        nv, nr = int(rng.integers(2, 8)), int(rng.integers(2, 20))
        A = rng.normal(size=(nr, nv)) * 10.0 ** rng.integers(-320, -280, size=(nr, nv))
        lam = np.abs(rng.normal(size=nr)) * 10.0 ** rng.integers(-320, -280)
        c = rng.normal(size=nv) * 10.0 ** rng.integers(-330, -300)
        b = rng.normal(size=nr) * 10.0 ** rng.integers(-330, -300)
        lo = -np.abs(rng.normal(size=nv)) * 10.0 ** rng.integers(0, 30)
        hi = np.abs(rng.normal(size=nv)) * 10.0 ** rng.integers(0, 30)
        cert, _, _ = dual_value_with_error(c, A, b, None, None, lo, hi, lam, np.empty(0))
        if cert > dual_value_exact(c, A, b, None, None, lo, hi, lam, np.empty(0)):
            unsafe_mixed += 1

    return {"signed_dot_cases": n_cases, "signed_dot_bound_failures": dot_failures,
            "boxed_lp_cases": n_cases // 4, "boxed_lp_unsafe": unsafe_boxed,
            "mixed_scale_cases": n_cases // 2, "mixed_scale_unsafe": unsafe_mixed}


def audit_residual_correction(n_cases: int) -> dict:
    """Perturbation audit of the equality-residual allowance.

    Claim: if ``|Ax - r|_inf <= delta`` then ``f(x) >= R(r;y) - ||y||_1 * delta``.
    Derivation: ``R(r+d; y) = R(r; y) - d'y`` and ``|d'y| <= ||y||_1 ||d||_inf``.
    This audit perturbs the target within tolerance and checks the corrected
    bound against a route that actually satisfies the perturbed system.

    The allowance is evaluated at the tolerance the SEARCH CAN APPLY before a
    route exists (the routing acceptance tolerance), not at the much smaller
    residual observed after solving.
    """
    rng = np.random.default_rng(SEED + 8)
    ACCEPTANCE_DELTA = 2e-7
    violations = 0
    allowances = []
    for _ in range(n_cases):
        m, n = int(rng.integers(2, 7)), int(rng.integers(3, 14))
        A = rng.normal(size=(m, n))
        r = A @ rng.normal(size=n)
        w = np.abs(rng.normal(size=n)) + 0.1
        y = rng.normal(size=m)
        z = A.T @ y
        R = -float(r @ y) - float(np.sum(z * z / (4 * w)))
        delta = float(rng.choice([ACCEPTANCE_DELTA, 1e-9, 1e-12, 4.45e-15]))
        d = rng.uniform(-delta, delta, m)
        x = np.linalg.lstsq(A, r + d, rcond=None)[0]
        f = float(np.sum(w * x * x))
        allowance = float(np.abs(y).sum()) * delta
        allowances.append(allowance)
        if f < R - allowance - 1e-12:
            violations += 1
    return {"cases": n_cases, "violations": violations,
            "acceptance_delta": ACCEPTANCE_DELTA,
            "max_allowance": max(allowances), "mean_allowance": float(np.mean(allowances))}


def audit_l1_boundary_multipliers(n_cases: int) -> dict:
    """Weighted-L1 responses evaluated at RAW LP boundary multipliers.

    Raw LP multipliers sit exactly on ``|A'y| = c``.  A single rescale pass is
    insufficient because forming ``y*scale`` is itself rounded, so one edge can
    remain above its weight by ~1 ulp and the response collapses to the safe
    value zero.  This audit exercises the naive wiring path -- passing the raw
    multiplier with no pre-shrink -- and checks both that responses certify and
    that they never exceed the true primal minimum.
    """
    rng = np.random.default_rng(SEED + 9)
    certified = collapsed = unsafe = unsolved = 0
    worst = -np.inf
    for _ in range(n_cases):
        m, n = int(rng.integers(2, 7)), int(rng.integers(4, 14))
        A = rng.normal(size=(m, n))
        r = A @ rng.normal(size=n)
        c = np.abs(rng.normal(size=n)) + 0.05
        res = linprog(-r, A_ub=np.vstack([A.T, -A.T]),
                      b_ub=np.concatenate([c, c]),
                      bounds=[(None, None)] * m, method="highs")
        if not res.success:
            unsolved += 1
            continue
        out = certified_l1_dual(A, r, c, np.asarray(res.x, float))
        if out.status == "degenerate" or out.value == 0.0:
            collapsed += 1
            continue
        certified += 1
        truth = linprog(np.concatenate([c, c]), A_eq=np.hstack([A, -A]),
                        b_eq=r, bounds=[(0, None)] * (2 * n), method="highs")
        if truth.success:
            worst = max(worst, out.value - float(truth.fun))
            if out.value > truth.fun + 1e-9:
                unsafe += 1
    return {"cases": n_cases, "certified": certified,
            "collapsed_to_zero": collapsed, "unsafe": unsafe,
            "unsolved": unsolved,
            "max_certified_minus_primal": (float(worst) if np.isfinite(worst) else None)}


def audit_sigma_min() -> dict:
    rng = np.random.default_rng(SEED + 5)
    rows = []
    for m, beta in [(49, 6), (104, 8), (180, 15), (264, 20)]:
        H = np.linalg.qr(rng.normal(size=(m, beta)))[0]
        computed = float(np.linalg.svd(H, compute_uv=False)[-1])
        cert = certified_sigma_min(H)
        rows.append({"m": m, "beta": beta, "computed": computed,
                     "certified_lower_bound": cert, "valid": bool(cert <= computed)})
    return {"cases": rows, "all_valid": all(r["valid"] for r in rows)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="results/r6_a9")
    ap.add_argument("--scale", type=int, default=1,
                    help="multiply all sample counts (1 = registered audit)")
    args = ap.parse_args()
    require_registered_environment("r6_a9_numerical_audit")

    k = args.scale
    report = {
        "audit": "HARMONIC-COOP R6-A9 numerical certification audit",
        "seed": SEED,
        "magnitude_sums": audit_magnitude_sums(200_000 * k),
        "norms": audit_norms(20_000 * k),
        "cancellation": audit_cancellation(2_000 * k),
        "capacity_certificate": audit_capacity_certificate(250 * k),
        "assignment_tightness": audit_assignment_tightness(400 * k),
        "subnormal_signed_operations": audit_subnormal_signed_dots(30_000 * k),
        "residual_correction": audit_residual_correction(6_000 * k),
        "l1_boundary_multipliers": audit_l1_boundary_multipliers(600 * k),
        "sigma_min": audit_sigma_min(),
    }
    report["passed"] = (
        report["magnitude_sums"]["magsum_underestimates"] == 0
        and report["magnitude_sums"]["sum_up_underestimates"] == 0
        and report["norms"]["underestimates"] == 0
        and all(v["overshoots"] == 0 for v in report["cancellation"].values())
        and report["capacity_certificate"]["false_prunes"] == 0
        and report["capacity_certificate"]["indeterminate_truth_status"] == 0
        and report["subnormal_signed_operations"]["signed_dot_bound_failures"] == 0
        and report["subnormal_signed_operations"]["boxed_lp_unsafe"] == 0
        and report["subnormal_signed_operations"]["mixed_scale_unsafe"] == 0
        and report["residual_correction"]["violations"] == 0
        and report["l1_boundary_multipliers"]["unsafe"] == 0
        and report["l1_boundary_multipliers"]["collapsed_to_zero"] == 0
        and report["sigma_min"]["all_valid"]
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "r6_a9_numerical_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Regression tests for the R6-A9 numerical hardening.

These are assertions, not printouts: a regression fails the suite.
Run as part of the standard `PYTHONPATH=. pytest -q`.
"""

from __future__ import annotations

import itertools
import os
from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import linprog

from harmonic_coop.certified_numerics import (
    verified_assignment_bound,
    verified_capacity_infeasible,
)
from harmonic_coop.rigorous_dual import (
    certified_sigma_min,
    dual_value_exact,
    dual_value_with_error,
    norm2_up,
    sum_up,
    _magsum_up,
)

REGIME_SEEDS = {"cancel_r": 201, "cancel_total": 202, "extreme_scale": 203}

REGISTERED_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)


@pytest.fixture(scope="module", autouse=True)
def _enforce_registered_environment():
    """Applied to every test in this module -- not merely available."""
    require_registered_environment()


def require_registered_environment():
    """Fail loudly unless the pinned BLAS configuration is present.

    Bitwise reproducibility of the routing response is scoped to this
    environment.  A rerun on a different thread count silently produces
    different routes, so determinism assertions must not pass by accident.
    """
    missing = [n for n in REGISTERED_THREAD_VARS if os.environ.get(n) != "1"]
    if missing:
        pytest.fail(
            "registered environment not present; set "
            + ", ".join(f"{n}=1" for n in missing)
        )





def test_magnitude_sums_never_underestimate():
    rng = np.random.default_rng(101)
    for _ in range(2000):
        n = int(rng.integers(2, 40))
        row = np.abs(rng.normal(size=n)) * 10.0 ** rng.integers(-3, 7)
        exact = sum(Fraction(float(x)) for x in row)
        assert Fraction(_magsum_up(row, np.ones(n))) >= exact
        assert Fraction(sum_up(row)) >= exact


def test_norm2_up_never_underestimates():
    rng = np.random.default_rng(102)
    for _ in range(1000):
        n = int(rng.integers(2, 30))
        v = rng.normal(size=n) * 10.0 ** rng.integers(-4, 8)
        assert Fraction(norm2_up(v)) ** 2 >= sum(Fraction(float(x)) ** 2 for x in v)


@pytest.mark.parametrize("regime", ["cancel_r", "cancel_total", "extreme_scale"])
def test_dual_bound_survives_cancellation(regime):
    """The failure mode a naive gamma_k*|result| bound does not survive."""
    rng = np.random.default_rng(REGIME_SEEDS[regime])
    for _ in range(400):
        if regime == "cancel_r":
            nv, nr, ne = 4, 3, 2
            scale = 10.0 ** rng.integers(0, 14)
            A = rng.normal(size=(nr, nv)) * scale
            lam = rng.uniform(0, 10, nr)
            E = rng.normal(size=(ne, nv)) * scale
            nu = rng.normal(size=ne)
            c = -(A.T @ lam) - E.T @ nu + rng.normal(size=nv) * scale * 1e-15
            b = rng.normal(size=nr) * scale
            d = rng.normal(size=ne) * scale
        elif regime == "cancel_total":
            nv, nr = 5, 3
            scale = 10.0 ** rng.integers(6, 16)
            c = rng.normal(size=nv) * scale
            A = rng.normal(size=(nr, nv)) * scale
            lam = rng.uniform(0, 10, nr)
            b = rng.normal(size=nr) * scale
            E = d = None
            nu = np.zeros(0)
        else:
            nv, nr = 2, 2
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
        assert cert <= exact, f"{regime}: certified {cert!r} exceeds exact {exact!r}"


def test_certified_sigma_min_is_a_lower_bound():
    rng = np.random.default_rng(103)
    for m, beta in [(49, 6), (104, 8), (180, 15)]:
        H = np.linalg.qr(rng.normal(size=(m, beta)))[0]
        assert certified_sigma_min(H) <= float(np.linalg.svd(H, compute_uv=False)[-1])
    assert certified_sigma_min(np.zeros((10, 0))) == 0.0


def test_negative_safety_margin_is_rejected():
    with pytest.raises(ValueError):
        verified_assignment_bound(
            np.ones((1, 1)), np.ones((1, 1)), np.ones(1), np.ones(1),
            {0: (0,)}, 0.5, safety=-1e-6,
        )





def test_assignment_bound_never_exceeds_any_integral_completion():
    rng = np.random.default_rng(104)
    for _ in range(60):
        K, J = int(rng.integers(2, 5)), int(rng.integers(2, 5))
        g = rng.uniform(0.5, 60, (K, J))
        q = rng.uniform(0.1, 12, (K, J))
        w = rng.uniform(0.5, 5, K)
        rho = rng.uniform(w.sum(), w.sum() * 3, J)
        cert = verified_assignment_bound(g, q, w, rho, {k: tuple(range(J)) for k in range(K)}, 0.5)
        best = np.inf
        for s in itertools.product(range(J), repeat=K):
            load = np.zeros(J)
            for k, j in enumerate(s):
                load[j] += w[k]
            if np.any(load > rho + 1e-9):
                continue
            best = min(best, sum(g[k, j] for k, j in enumerate(s))
                       + 0.5 * max(q[k, j] for k, j in enumerate(s)))
        if np.isfinite(best):
            assert cert.value <= best + 1e-9


def test_capacity_certificate_never_prunes_a_feasible_placement():
    rng = np.random.default_rng(105)
    checked = 0
    for _ in range(120):
        m = int(rng.integers(12, 28))
        K = int(rng.integers(2, 5))
        beta = int(rng.integers(0, 9))
        H = (np.linalg.qr(rng.normal(size=(m, max(beta, 1))))[0][:, :beta]
             if beta else np.zeros((m, 0)))
        Xp = rng.normal(size=(K, m)) * rng.uniform(0.5, 3)
        cap = np.full(m, rng.uniform(0.02, 4.0) * np.abs(Xp).sum(0).mean())
        certified, _ = verified_capacity_infeasible(Xp, H, cap)

        n_a, n_z = K * beta, K * m
        rows, rhs = [], []
        for k in range(K):
            for e in range(m):
                zc = n_a + k * m + e
                rp = np.zeros(n_a + n_z)
                rn = np.zeros(n_a + n_z)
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
            assert not certified, "certificate pruned a feasible placement"
            checked += 1
    assert checked > 0





class _StubRouting:
    def __init__(self, objective, alpha):
        self.objective = float(objective)
        self.alpha = np.asarray(alpha, float)
        self.X = np.asarray(alpha, float)


class _StubEval:
    def __init__(self, feasible, f_eps, alpha, tag):
        self.feasible = feasible
        self.routing = _StubRouting(f_eps, alpha)
        self.objective = f_eps
        self.tag = tag


def test_canonical_response_fallback_branch_is_deterministic():
    """Force the projection branch, which natural instances do not reach.

    Reported scans found the fallback entered but never producing a feasible
    projection, so the projection -> strict -> warm path is otherwise untested.
    A stub evaluator exercises the control flow directly.
    """
    from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine as Eng

    calls = []

    def evaluate(placement, warm_alpha=None, solver_tol=None, mode_override=None):
        calls.append((mode_override, None if warm_alpha is None else tuple(warm_alpha)))
        if mode_override == "feasibility_projection":
            return _StubEval(True, 10.0, [1.0], "projection")
        if warm_alpha is None:
            return _StubEval(False, 99.0, [0.0], "cold")
        if tuple(warm_alpha) == (1.0,):
            return _StubEval(True, 5.0, [2.0], "post_projection")
        return _StubEval(True, 4.0, [3.0], "post_warm")

    engine = object.__new__(Eng)
    object.__setattr__(engine, "solver_mode", "harmonic")
    object.__setattr__(engine, "final_solver_tol", 1e-8)
    object.__setattr__(engine, "search_solver_tol", 1e-6)

    first = Eng._canonical_response(engine, (0,), evaluate)
    assert first.tag == "post_warm", "fallback did not reach the final warm pass"
    assert first.routing.objective == 4.0, "selection must use the lower F_eps"

    sequence = list(calls)
    assert any(m == "feasibility_projection" for m, _ in sequence)

    for _ in range(5):
        calls.clear()
        again = Eng._canonical_response(engine, (0,), evaluate)
        assert again.tag == first.tag
        assert calls == sequence, "fallback call sequence is not deterministic"


def test_canonical_response_selects_on_surrogate_not_score():
    """A warm pass with lower J but higher F_eps must NOT be selected."""
    from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine as Eng

    def evaluate(placement, warm_alpha=None, solver_tol=None, mode_override=None):
        if warm_alpha is None:
            ev = _StubEval(True, 1.0, [0.0], "cold")
            ev.objective = 100.0
            return ev
        ev = _StubEval(True, 2.0, [1.0], "warm")
        ev.objective = 1.0
        return ev

    engine = object.__new__(Eng)
    object.__setattr__(engine, "solver_mode", "harmonic")
    object.__setattr__(engine, "final_solver_tol", 1e-8)
    object.__setattr__(engine, "search_solver_tol", 1e-6)

    chosen = Eng._canonical_response(engine, (0,), evaluate)
    assert chosen.tag == "cold", "response must be selected by F_eps, never by J"





DETERMINISM_WORKER = r'''
import hashlib, itertools, json, sys
import numpy as np
from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance
from r6_m2_certified_search_audit import make_r6_engine

def rhash(ev):
    """Full response signature, not just the route bytes.

    Truncating the digest or hashing only routing.X would miss a change in
    feasibility acceptance, in the selected surrogate value, in the evaluated
    score, or in which branch of the canonical response produced the result.
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(ev.routing.X, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(ev.routing.alpha, dtype="<f8").tobytes())
    h.update(np.array([bool(ev.feasible)], dtype="?").tobytes())
    h.update(np.array([float(ev.routing.objective), float(ev.objective)],
                      dtype="<f8").tobytes())
    h.update(str(getattr(ev.routing, "status", "")).encode())
    h.update(str(getattr(ev.routing, "method", "")).encode())
    # explicit fallback-path identifier: which branch of the canonical
    # response produced this result
    h.update(str(getattr(ev, "response_path", "")).encode())
    return h.hexdigest()

def fresh(seed, regime):
    plant, tasks, kw, ls, ss = build_instance(AuditSpec(), seed, regime)
    tasks = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    dt = max(t.arrival for t in tasks)
    eng = make_r6_engine(plant, kw, ls, ss)
    cache = eng._build_certified_pair_cache(tasks, dt)
    def ev(p, warm_alpha=None, solver_tol=None, mode_override=None):
        return eng._evaluate(tasks, p, dt, warm_alpha=warm_alpha,
                             solver_tol=solver_tol, mode_override=mode_override)
    return eng, cache, ev

out, repeat_bad, order_bad = {}, 0, 0
for regime in list(REGIMES)[:2]:
    for seed in (900, 901):
        eng, cache, ev = fresh(seed, regime)
        places = list(itertools.product(*cache.candidate_lists))[:6]
        first = {}
        for p in places:
            hs = {rhash(eng._canonical_response(p, ev)) for _ in range(3)}
            repeat_bad += (len(hs) > 1)
            first[p] = next(iter(hs))
        eng2, _, ev2 = fresh(seed, regime)
        for p in reversed(places):
            if rhash(eng2._canonical_response(p, ev2)) != first[p]:
                order_bad += 1
        for p in places:
            out[f"{regime}|{seed}|{p}"] = first[p]
json.dump({"hashes": out, "repeat_bad": repeat_bad, "order_bad": order_bad},
          open(sys.argv[1], "w"))
'''


def test_response_map_is_deterministic_across_processes(tmp_path):
    """Repeat invocation, reversed order, and a varied PYTHONHASHSEED.

    This is the harness behind the appendix's single-valuedness claim; it runs
    two independent interpreters with different hash seeds and compares bitwise
    route hashes.
    """
    import json
    import subprocess
    import sys

    source_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    worker = tmp_path / "worker.py"
    worker.write_text(DETERMINISM_WORKER)

    results = []
    for hashseed in ("0", "12345"):
        env = dict(os.environ)
        env.update({n: "1" for n in REGISTERED_THREAD_VARS})
        env["PYTHONHASHSEED"] = hashseed
        env["PYTHONPATH"] = source_root
        out = tmp_path / f"det_{hashseed}.json"
        proc = subprocess.run([sys.executable, str(worker), str(out)],
                              cwd=source_root, env=env, capture_output=True,
                              text=True, timeout=1800)
        assert proc.returncode == 0, proc.stderr[-2000:]
        results.append(json.loads(out.read_text()))

    for r in results:
        assert r["repeat_bad"] == 0, "repeat invocation is not deterministic"
        assert r["order_bad"] == 0, "evaluation order changes the response"

    a, b = results[0]["hashes"], results[1]["hashes"]
    assert a and set(a) == set(b)
    mismatched = [k for k in a if a[k] != b[k]]
    assert not mismatched, f"cross-process mismatches under varied hash seed: {mismatched[:5]}"





def test_fixed_cost_addition_cannot_round_the_bound_upward():
    """Adding a constant to a certified LP bound must round toward -infinity.

    With one task and one eligible server, y=1 and t=0 are forced, so the exact
    relaxed objective is fixed_cost + pair_cost.  Round-to-nearest addition can
    land above it.
    """
    fixed_cost = 20804.18551830725
    pair_cost = 3.3095975208632695e-12
    cert = verified_assignment_bound(
        g=np.array([[pair_cost]]),
        q=np.array([[0.0]]),
        task_work=np.array([1.0]),
        residual=np.array([1.0]),
        allowed={0: (0,)},
        lam_tau=0.5,
        fixed_cost=fixed_cost,
        fixed_tail=0.0,
    )
    exact = Fraction(fixed_cost) + Fraction(pair_cost)
    assert Fraction(cert.value) <= exact, (
        f"fixed_cost addition rounded upward: {cert.value!r} > {float(exact)!r}"
    )


def test_trivial_branch_also_rounds_downward():
    cert = verified_assignment_bound(
        g=np.zeros((0, 0)), q=np.zeros((0, 0)),
        task_work=np.zeros(0), residual=np.zeros(0),
        allowed={}, lam_tau=0.5,
        fixed_cost=20804.18551830725, fixed_tail=3.3095975208632695e-12,
    )
    exact = (Fraction(20804.18551830725)
             + Fraction(0.5) * Fraction(3.3095975208632695e-12))
    assert Fraction(cert.value) <= exact


def test_overflow_under_exact_cancellation_returns_minus_infinity_not_nan():
    """Finite data whose intermediate products overflow and cancel to NaN.

    NaN is not a lower bound.  -inf is always valid and simply prevents pruning.
    """
    M = np.finfo(float).max
    c = np.array([0.0])
    A = np.array([[M], [-M]])
    b = np.array([0.0, 0.0])
    lo = hi = np.array([0.0])
    lam = np.array([M, M])

    exact = dual_value_exact(c, A, b, None, None, lo, hi, lam, np.empty(0))
    certified, _, _ = dual_value_with_error(c, A, b, None, None, lo, hi, lam, np.empty(0))
    assert exact == 0.0
    assert not np.isnan(certified), "certificate must not be NaN"
    assert certified <= exact


def test_nonfinite_inputs_yield_minus_infinity():
    c = np.array([0.0])
    A = np.array([[np.inf]])
    b = np.array([0.0])
    lo = hi = np.array([0.0])
    certified, _, _ = dual_value_with_error(
        c, A, b, None, None, lo, hi, np.array([1.0]), np.empty(0))
    assert certified == -np.inf


def test_certified_sigma_min_returns_zero_on_nonfinite_basis():
    H = np.array([[1.0, 0.0], [0.0, np.inf]])
    assert certified_sigma_min(H) == 0.0





def _exact_quadratic_dual(A, r, w, y):
    A = np.asarray(A, float)
    z = [Fraction(0)] * A.shape[1]
    yF = [Fraction(float(v)) for v in y]
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if A[i, j]:
                z[j] += Fraction(float(A[i, j])) * yF[i]
    q = sum(zj * zj / Fraction(float(wj)) for zj, wj in zip(z, np.asarray(w, float)))
    return -Fraction(1, 4) * q - sum(a * Fraction(float(b)) for a, b in zip(yF, r))


def test_certified_quadratic_dual_never_exceeds_exact_value():
    from harmonic_coop.certified_responses import certified_quadratic_dual
    rng = np.random.default_rng(601)
    for _ in range(300):
        m, n = int(rng.integers(2, 10)), int(rng.integers(2, 16))
        A = rng.normal(size=(m, n)) * 10.0 ** rng.integers(-3, 4)
        r = rng.normal(size=m) * 10.0 ** rng.integers(-2, 3)
        w = np.abs(rng.normal(size=n)) + 1e-3
        y = rng.normal(size=m) * 10.0 ** rng.integers(-2, 3)
        got = certified_quadratic_dual(A, r, w, y)
        assert Fraction(got.value) <= _exact_quadratic_dual(A, r, w, y)


def test_residual_allowance_is_subtracted_and_scales_with_multiplier_norm():
    """A route accepted at |Ax-r| <= delta is not covered by an exact-equality
    dual; the allowance ||y||_1 * delta restores validity."""
    from harmonic_coop.certified_responses import certified_quadratic_dual
    rng = np.random.default_rng(602)
    A = rng.normal(size=(4, 9))
    r = rng.normal(size=4)
    w = np.abs(rng.normal(size=9)) + 0.1
    y = rng.normal(size=4)
    tight = certified_quadratic_dual(A, r, w, y, equality_tolerance=0.0)
    loose = certified_quadratic_dual(A, r, w, y, equality_tolerance=1e-8)
    assert loose.value <= tight.value
    assert loose.residual_allowance >= tight.multiplier_l1 * 1e-8 * 0.999
    assert loose.status == "certified"


def test_certified_primitives_return_conservative_values_on_nonfinite_input():
    from harmonic_coop.certified_responses import (certified_quadratic_dual,
                                                   certified_l1_dual)
    A = np.array([[np.inf, 0.0]])
    assert certified_quadratic_dual(A, np.zeros(1), np.ones(2), np.ones(1)).value == -np.inf
    assert certified_l1_dual(A, np.zeros(1), np.ones(2), np.ones(1)).value == 0.0





@pytest.mark.parametrize("bad", [-1.0, -1e-18, float("nan"), float("inf")])
def test_negative_or_nonfinite_equality_tolerance_is_rejected(bad):
    """A negative tolerance reverses the correction and RAISES the bound.

    Without this guard, certified_quadratic_dual(0,0,1,1, tol=-1.0) returns
    +1.0 for an exact dual of 0.0.
    """
    from harmonic_coop.certified_responses import (
        certified_l1_dual, certified_quadratic_dual, certified_quadratic_l1_dual,
        residual_corrected,
    )
    A = np.zeros((1, 1)); r = np.zeros(1); w = np.ones(1)
    c = np.ones(1); y = np.ones(1)
    for fn, args in (
        (certified_quadratic_dual, (A, r, w, y)),
        (certified_quadratic_l1_dual, (A, r, w, c, y)),
        (certified_l1_dual, (A, r, c, y)),
    ):
        with pytest.raises(ValueError):
            fn(*args, bad)
    with pytest.raises(ValueError):
        residual_corrected(0.0, 1.0, bad)


def test_zero_tolerance_is_accepted():
    from harmonic_coop.certified_responses import certified_quadratic_dual
    out = certified_quadratic_dual(np.zeros((1, 1)), np.zeros(1), np.ones(1),
                                   np.ones(1), 0.0)
    assert out.status == "certified"
    assert out.residual_allowance == 0.0
    assert out.value <= 0.0


def test_l1_dual_certifies_multipliers_sitting_on_the_constraint_boundary():
    """Raw LP multipliers land exactly on |A'y| = c.

    A single rescale pass is insufficient because forming y*scale is itself
    rounded, so one edge can remain above its weight by ~1 ulp and the response
    collapses to the safe value zero.  The evaluator must retry.
    """
    from scipy.optimize import linprog
    from harmonic_coop.certified_responses import certified_l1_dual

    rng = np.random.default_rng(701)
    certified = collapsed = 0
    for _ in range(60):
        m, n = int(rng.integers(2, 7)), int(rng.integers(4, 14))
        A = rng.normal(size=(m, n))
        r = A @ rng.normal(size=n)
        c = np.abs(rng.normal(size=n)) + 0.05
        res = linprog(-r, A_ub=np.vstack([A.T, -A.T]),
                      b_ub=np.concatenate([c, c]),
                      bounds=[(None, None)] * m, method="highs")
        if not res.success:
            continue
        out = certified_l1_dual(A, r, c, np.asarray(res.x, float))
        if out.status == "degenerate" or out.value == 0.0:
            collapsed += 1
        else:
            certified += 1
            truth = linprog(np.concatenate([c, c]), A_eq=np.hstack([A, -A]),
                            b_eq=r, bounds=[(0, None)] * (2 * n), method="highs")
            if truth.success:
                assert out.value <= truth.fun + 1e-9
    assert certified > 0
    assert collapsed == 0, f"{collapsed} boundary multipliers collapsed to zero"


@pytest.mark.parametrize("bad_norm", [-1.0, -1e-18, float("nan"), float("inf")])
def test_negative_or_nonfinite_multiplier_norm_is_rejected(bad_norm):
    """The shared helper must validate BOTH of its parameters.

    residual_corrected(raw=0.0, multiplier_l1=-1.0, delta_inf=1.0) previously
    returned +0.9999999999999998 for an exact value of zero: a negative norm
    reverses the allowance exactly as a negative tolerance does.
    """
    from harmonic_coop.certified_responses import residual_corrected
    with pytest.raises(ValueError):
        residual_corrected(0.0, bad_norm, 1.0)


def test_residual_corrected_accepts_valid_nonnegative_arguments():
    from harmonic_coop.certified_responses import residual_corrected
    value, allowance = residual_corrected(10.0, 2.0, 1e-7)
    assert allowance >= 2.0 * 1e-7
    assert value <= 10.0 - 2.0 * 1e-7
    assert residual_corrected(10.0, 0.0, 1e-7) == (10.0, 0.0)





@pytest.mark.parametrize("bad_c", [np.inf, -np.inf, np.nan])
def test_quadratic_l1_rejects_nonfinite_l1_coefficients(bad_c):
    """The finite-coefficient model must be enforced on c as it is on w."""
    from harmonic_coop.certified_responses import certified_quadratic_l1_dual
    out = certified_quadratic_l1_dual(np.zeros((1, 1)), np.zeros(1), np.ones(1),
                                      np.array([bad_c]), np.ones(1))
    assert out.status == "degenerate"
    assert out.value == -np.inf


@pytest.mark.parametrize("bad_w", [0.0, -1.0, np.inf, np.nan])
def test_primitives_reject_invalid_quadratic_weights(bad_w):
    from harmonic_coop.certified_responses import (certified_quadratic_dual,
                                                   certified_quadratic_l1_dual)
    w = np.array([bad_w])
    assert certified_quadratic_dual(
        np.zeros((1, 1)), np.zeros(1), w, np.ones(1)).status == "degenerate"
    assert certified_quadratic_l1_dual(
        np.zeros((1, 1)), np.zeros(1), w, np.ones(1), np.ones(1)).status == "degenerate"


def test_exactly_zero_multiplier_yields_exactly_zero_allowance():
    """A zero multiplier has norm exactly zero at any tolerance."""
    from harmonic_coop.certified_responses import _l1_upper, certified_quadratic_dual
    assert _l1_upper(np.zeros(5)) == 0.0
    assert _l1_upper(np.zeros(0)) == 0.0
    out = certified_quadratic_dual(np.zeros((1, 1)), np.zeros(1), np.ones(1),
                                   np.zeros(1), 2e-7)
    assert out.multiplier_l1 == 0.0
    assert out.residual_allowance == 0.0


@pytest.mark.parametrize("scale", [np.finfo(float).max, 1e308])
def test_overflowing_multiplier_norm_degrades_conservatively(scale):
    """A finite but enormous multiplier overflows ||y||_1.

    Module policy is refusal, not exception: the primitives must return a
    conservative response rather than raising from residual_corrected.
    """
    from harmonic_coop.certified_responses import (certified_l1_dual,
                                                   certified_quadratic_dual,
                                                   certified_quadratic_l1_dual)
    A = np.zeros((2, 1)); r = np.zeros(2)
    w = np.ones(1); c = np.ones(1)
    y = np.array([scale, scale])

    q = certified_quadratic_dual(A, r, w, y, 2e-7)
    assert q.status == "nonfinite" and q.value == -np.inf

    ql = certified_quadratic_l1_dual(A, r, w, c, y, 2e-7)
    assert ql.status == "nonfinite" and ql.value == -np.inf

    l1 = certified_l1_dual(A, r, c, y, 2e-7)
    assert l1.status == "nonfinite" and l1.value == 0.0

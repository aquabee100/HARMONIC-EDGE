"""Extended reduced/full-space numerical-equivalence certificate.

The certificate sweeps K in {2,3,4,6} over six seeds and records numerical
success, feasibility residuals, attained objective gaps, iterations, repeated
timings, and the local reduced-Hessian spectrum.

The positive commodity ridge makes the mathematical minimizer unique, but this
certificate does not claim that two independently terminated numerical solvers
return identical flow vectors. Flow-level identity is therefore not a pass
criterion. Local Hessian condition numbers are descriptive only and are not
used as a causal explanation for solver discrepancies.

Usage:
    python certify_reduction.py --output ../audits/certify_reduction.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import __version__ as scipy_version

import harmonic_coop as hc
from stage3_configs import build_stage3_plant, engine_kwargs, generate_stage3_tasks
from harmonic_coop.registered_environment import require_registered_environment

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
TIMING_REPETITIONS = 5
K_VALUES = (2, 3, 4, 6)
SEEDS = tuple(range(6))
SCALE = "N30"
OBJECTIVE_TOLERANCE = 1e-6
RESIDUAL_TOLERANCE = 1e-6


def reduced_hessian(cost, H: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Return the exact local reduced Hessian at ``X``."""
    K, m = X.shape
    beta = H.shape[1]
    eps = cost.smooth_eps
    s = np.sqrt(X * X + eps * eps)
    t = X / s
    u = eps * eps / s**3
    load = s.sum(axis=0)
    marginal = cost.q * load + cost.d
    W = cost.commodity_linear
    diag = (
        marginal[None, :] + (W if W is not None else 0.0)
    ) * u + cost.commodity_ridge

    Hr = np.zeros((K * beta, K * beta))
    for e in range(m):
        block = cost.q[e] * np.outer(t[:, e], t[:, e]) + np.diag(diag[:, e])
        outer_h = np.outer(H[e], H[e])
        for k in range(K):
            for j in range(K):
                Hr[
                    k * beta:(k + 1) * beta,
                    j * beta:(j + 1) * beta,
                ] += block[k, j] * outer_h
    return 0.5 * (Hr + Hr.T)


def timed(fn, repetitions: int = TIMING_REPETITIONS):
    fn()
    outputs = []
    samples = []
    for _ in range(repetitions):
        t0 = perf_counter()
        outputs.append(fn())
        samples.append(perf_counter() - t0)


    objectives = np.asarray([o.objective for o in outputs], dtype=float)
    return (
        outputs[-1],
        float(np.median(samples)),
        float(np.std(samples)),
        float(np.max(objectives) - np.min(objectives)),
    )


def one_case(scale: str, K: int, seed: int, timing_repetitions: int = TIMING_REPETITIONS) -> dict:
    plant, hot = build_stage3_plant(scale, seed)
    tasks = generate_stage3_tasks(plant, hot, scale, 1.2, "high", seed)[:K]
    if len(tasks) < K:
        return {"scale": scale, "K": K, "seed": seed, "skipped": "insufficient_tasks"}

    eng = hc.DynamicHarmonicOffloadingEngine(
        plant, solver_mode="harmonic", **engine_kwargs()
    )
    t = max(task.arrival for task in tasks)
    placement = eng._initial_placement(tasks, t)
    commodities = eng._commodities(tasks, placement)
    cost = eng._routing_cost(t, tasks, placement)
    capacity = eng._batch_capacity()
    Xp = hc.particular_flows(plant.cx, commodities)

    reduced, t_red, sd_red, repeat_red = timed(
        lambda: hc.solve_multicommodity_harmonic(
            plant.cx,
            commodities,
            cost,
            capacity,
            harmonic=eng._harmonic,
            X_p=Xp,
        ),
        repetitions=timing_repetitions,
    )
    reference, t_ref, sd_ref, repeat_ref = timed(
        lambda: hc.solve_multicommodity_full_reference(
            plant.cx,
            commodities,
            cost,
            capacity,
            X0=Xp,
            max_iter=1500,
        ),
        repetitions=timing_repetitions,
    )
    comparison = hc.compare_reduced_to_reference(reduced, reference)
    eig = np.linalg.eigvalsh(
        reduced_hessian(cost, eng._harmonic.H, reduced.X)
    )
    lam_min = float(eig.min())
    lam_max = float(eig.max())

    return {
        "scale": scale,
        "K": K,
        "seed": seed,
        "beta_1": int(reduced.beta_1),
        "reduced_dimension": int(reduced.reduced_dimension),
        "full_dimension": int(reduced.full_dimension),
        "reduced_success": bool(reduced.success),
        "reference_success": bool(reference.success),
        "relative_objective_gap": float(comparison["relative_objective_gap"]),
        "signed_objective_difference": float(
            reduced.objective - reference.objective
        ),
        "flow_l2_gap_descriptive_only": float(comparison["flow_l2_gap"]),
        "flow_level_identity_certified": False,
        "reduced_capacity_violation": float(reduced.capacity_violation),
        "reference_capacity_violation": float(reference.capacity_violation),
        "reduced_equality_violation": float(reduced.equality_violation),
        "reference_equality_violation": float(reference.equality_violation),
        "reduced_iterations": int(reduced.iterations),
        "reference_iterations": int(reference.iterations),
        "reduced_runtime_median_s": t_red,
        "reduced_runtime_sd_s": sd_red,
        "reference_runtime_median_s": t_ref,
        "reference_runtime_sd_s": sd_ref,
        "reduced_objective_repeat_range": repeat_red,
        "reference_objective_repeat_range": repeat_ref,
        "reduced_method": reduced.method,
        "reference_method": reference.method,
        "commodity_ridge": float(cost.commodity_ridge),
        "local_hessian_lambda_min": lam_min,
        "local_hessian_lambda_max": lam_max,
        "local_hessian_condition_number_descriptive": (
            float(lam_max / lam_min) if lam_min > 0 else float("inf")
        ),
    }


def main() -> None:
    require_registered_environment("certify_reduction.py")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="certify_reduction.json")
    parser.add_argument("--scale", default=SCALE)
    parser.add_argument("--k-values", nargs="+", type=int, default=list(K_VALUES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--timing-repetitions", type=int, default=TIMING_REPETITIONS)
    args = parser.parse_args()

    cases = []
    for K in args.k_values:
        for seed in args.seeds:
            case = one_case(args.scale, K, seed, args.timing_repetitions)
            if not case.get("skipped"):
                cases.append(case)

    gaps = [case["relative_objective_gap"] for case in cases]
    summary = {
        "n_cases": len(cases),
        "K_values": list(args.k_values),
        "seeds": list(args.seeds),
        "all_reduced_success": all(case["reduced_success"] for case in cases),
        "all_reference_success": all(
            case["reference_success"] for case in cases
        ),
        "max_relative_objective_gap": max(gaps),
        "objective_tolerance": OBJECTIVE_TOLERANCE,
        "objective_tolerance_met": max(gaps) < OBJECTIVE_TOLERANCE,
        "max_reduced_equality_violation": max(
            case["reduced_equality_violation"] for case in cases
        ),
        "max_reduced_capacity_violation": max(
            case["reduced_capacity_violation"] for case in cases
        ),
        "residual_tolerance": RESIDUAL_TOLERANCE,
        "residual_tolerance_met": max(
            max(case["reduced_equality_violation"] for case in cases),
            max(case["reduced_capacity_violation"] for case in cases),
        ) < RESIDUAL_TOLERANCE,
        "global_strong_convexity_modulus_from_ridge": min(
            case["commodity_ridge"] for case in cases
        ),
        "min_local_reduced_hessian_eigenvalue_descriptive": min(
            case["local_hessian_lambda_min"] for case in cases
        ),
        "max_local_reduced_hessian_condition_number_descriptive": max(
            case["local_hessian_condition_number_descriptive"]
            for case in cases
        ),
        "flow_level_identity_certified": False,
        "flow_level_caveat": (
            "The mathematical minimizer is unique because the ridge is positive, "
            "but independently terminated solvers are certified only for attained "
            "objective agreement and feasibility residuals, not identical flows."
        ),
        "cases_where_reduced_attained_lower_objective": sum(
            case["signed_objective_difference"] < -1e-9 for case in cases
        ),
        "cases_where_reduced_attained_higher_objective": sum(
            case["signed_objective_difference"] > 1e-9 for case in cases
        ),
        "median_reference_to_reduced_runtime_ratio_environment_dependent": float(
            np.median(
                [
                    case["reference_runtime_median_s"]
                    / case["reduced_runtime_median_s"]
                    for case in cases
                ]
            )
        ),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy_version,
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "thread_env": {
                name: os.environ.get(name) for name in THREAD_VARS
            },
            "timing_repetitions": int(args.timing_repetitions),
            "timing_statistic": (
                "median of configured repetitions after one discarded warm-up"
            ),
            "runtime_ratio_caveat": (
                "Runtime ratios are environment dependent; report the trend "
                "rather than treating the point ratio as universal."
            ),
        },
    }
    summary["certificate_passed"] = bool(
        summary["all_reduced_success"]
        and summary["all_reference_success"]
        and summary["objective_tolerance_met"]
        and summary["residual_tolerance_met"]
    )

    report = {"summary": summary, "cases": cases}
    Path(args.output).write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if not summary["certificate_passed"]:
        raise SystemExit("EXTENDED REDUCTION CERTIFICATE FAILED")
    print("\nEXTENDED REDUCTION CERTIFICATE PASSED")


if __name__ == "__main__":
    main()

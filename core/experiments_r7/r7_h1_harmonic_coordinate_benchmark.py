"""R7-H1: matched benchmark for harmonic-coordinate reduction.

This campaign isolates the continuous routing formulation only.  For the same
cell complex, commodities, objective, capacities and starting particular flow
it compares:

  1) full edge-space SLSQP with explicit node/face equalities;
  2) reduced harmonic coordinates x = x_p + H alpha;
  3) a generic stacked-nullspace control x = x_p + N z.

The harmonic and generic-nullspace solvers deliberately span the same affine
feasible set.  Their agreement is a control, not a claimed advantage.  The
primary algorithmic quantity is the reduction K|E| -> K beta_1 and the matched
full-space/reduced runtime ratio.  The campaign also records harmonic edge
leverage diagnostics as input to the next topology-guided pruning stage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd

from harmonic_coop.hodge import harmonic_basis, harmonic_edge_leverage
from harmonic_coop.multicommodity import (
    generic_stacked_nullspace,
    solve_multicommodity_full_reference,
    solve_multicommodity_generic_nullspace,
    solve_multicommodity_harmonic,
)
from r4a4_strong_baselines_scaling import SCALING_SPECS, build_problem


def _iqr(values: list[float]) -> float:
    if not values:
        return float("nan")
    q1, q3 = np.percentile(np.asarray(values, float), [25, 75])
    return float(q3 - q1)


def run_case(scale: str, seed: int, repeats: int) -> tuple[list[dict], dict]:
    spec = next(s for s in SCALING_SPECS if s.name == scale)
    cx, commodities, cost, capacity, X_p = build_problem(spec, seed)

    t0 = perf_counter()
    harmonic = harmonic_basis(cx)
    harmonic_basis_s = perf_counter() - t0
    t0 = perf_counter()
    generic = generic_stacked_nullspace(cx)
    generic_basis_s = perf_counter() - t0

    leverage = harmonic_edge_leverage(harmonic)
    projector_gap = float(np.linalg.norm(harmonic.H @ harmonic.H.T - generic @ generic.T, ord="fro"))

    rows: list[dict] = []

    methods = ("harmonic", "generic", "full")
    for r in range(repeats):
        order = methods[r % 3 :] + methods[: r % 3]
        for method in order:
            if method == "harmonic":
                sol = solve_multicommodity_harmonic(
                    cx, commodities, cost, capacity,
                    harmonic=harmonic, X_p=X_p, max_iter=900, tol=1e-6,
                )
            elif method == "generic":
                sol = solve_multicommodity_generic_nullspace(
                    cx, commodities, cost, capacity,
                    N=generic, X_p=X_p, max_iter=900, tol=1e-6,
                )
            else:
                sol = solve_multicommodity_full_reference(
                    cx, commodities, cost, capacity,
                    X0=X_p, max_iter=1200, tol=1e-6,
                )
            rows.append({
                "scale": scale,
                "seed": seed,
                "repeat": r,
                "method": method,
                "success": int(sol.success),
                "objective": float(sol.objective),
                "solve_s": float(sol.solve_time_s),
                "iterations": int(sol.iterations),
                "capacity_violation": float(sol.capacity_violation),
                "equality_violation": float(sol.equality_violation),
            })

    df = pd.DataFrame(rows)
    stats = {}
    for method in methods:
        x = df[df.method == method]
        stats[method] = {
            "median_s": median(x.solve_s.tolist()),
            "iqr_s": _iqr(x.solve_s.tolist()),
            "median_iterations": median(x.iterations.tolist()),
            "all_success": bool(x.success.all()),
            "objective_median": median(x.objective.tolist()),
            "max_capacity_violation": float(x.capacity_violation.max()),
            "max_equality_violation": float(x.equality_violation.max()),
        }

    hobj = stats["harmonic"]["objective_median"]
    fobj = stats["full"]["objective_median"]
    gobj = stats["generic"]["objective_median"]
    summary = {
        "scale": scale,
        "seed": seed,
        "n_nodes": cx.n_nodes,
        "n_edges": cx.n_edges,
        "n_faces": cx.n_faces,
        "beta_1": harmonic.beta_1,
        "K": len(commodities),
        "full_dimension": len(commodities) * cx.n_edges,
        "harmonic_dimension": len(commodities) * harmonic.beta_1,
        "dimension_reduction_x": cx.n_edges / max(harmonic.beta_1, 1),
        "dimension_ratio": harmonic.beta_1 / max(cx.n_edges, 1),
        "harmonic_basis_s": harmonic_basis_s,
        "generic_basis_s": generic_basis_s,
        "projector_gap_fro": projector_gap,
        "harmonic_full_relative_objective_gap": abs(hobj - fobj) / max(abs(fobj), 1e-12),
        "harmonic_generic_relative_objective_gap": abs(hobj - gobj) / max(abs(hobj), 1e-12),
        "full_over_harmonic_median_speedup": stats["full"]["median_s"] / max(stats["harmonic"]["median_s"], 1e-12),
        "generic_over_harmonic_median_ratio": stats["generic"]["median_s"] / max(stats["harmonic"]["median_s"], 1e-12),
        "harmonic_leverage_min": float(leverage.min()) if leverage.size else 0.0,
        "harmonic_leverage_median": float(np.median(leverage)) if leverage.size else 0.0,
        "harmonic_leverage_max": float(leverage.max()) if leverage.size else 0.0,
        "harmonic_leverage_cv": float(np.std(leverage) / max(np.mean(leverage), 1e-15)) if leverage.size else 0.0,
        "harmonic_rigid_edges": int(np.sum(leverage <= 1e-14)),
        "method_stats": stats,
    }
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["G30", "G60"])
    ap.add_argument("--seed", type=int, default=600)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--output", type=Path, default=Path("results/r7_h1"))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    all_rows, all_summary = [], []
    for scale in args.scales:
        rows, summary = run_case(scale, args.seed, args.repeats)
        all_rows.extend(rows)
        all_summary.append(summary)
        print(json.dumps(summary, indent=2))

    pd.DataFrame(all_rows).to_csv(args.output / "runs.csv", index=False)

    pd.DataFrame([{k: v for k, v in s.items() if k != "method_stats"} for s in all_summary]).to_csv(
        args.output / "summary.csv", index=False
    )
    (args.output / "summary.json").write_text(json.dumps(all_summary, indent=2))


if __name__ == "__main__":
    main()

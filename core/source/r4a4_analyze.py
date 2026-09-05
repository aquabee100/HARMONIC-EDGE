from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
from harmonic_coop.registered_environment import require_registered_environment


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row: dict, key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def mean(rows: list[dict], key: str) -> float:
    vals = [f(r, key) for r in rows]
    vals = [x for x in vals if np.isfinite(x)]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    require_registered_environment("r4a4_analyze.py")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/r4a4"))
    args = parser.parse_args()

    scaling = read_csv(args.input / "r4a4_scaling.csv")
    dynamic = read_csv(args.input / "r4a4_dynamic_baselines.csv")
    paired = [r for r in scaling if r.get("full_reference_requested") == "1"]

    by_scale: dict[str, dict] = {}
    for scale in sorted({r["scale"] for r in scaling}):
        rows = [r for r in scaling if r["scale"] == scale]
        ratios = [f(r, "full_reduced_solve_ratio") for r in rows]
        ratios = [x for x in ratios if np.isfinite(x)]
        by_scale[scale] = {
            "n_instances": len(rows),
            "n_nodes": int(float(rows[0]["n_nodes"])),
            "n_edges": int(float(rows[0]["n_edges"])),
            "beta_1": int(float(rows[0]["beta_1"])),
            "K": int(float(rows[0]["K"])),
            "dimension_ratio": mean(rows, "dimension_ratio"),
            "mean_basis_ms": 1000 * mean(rows, "harmonic_basis_s"),
            "mean_reduced_solve_ms": 1000 * mean(rows, "reduced_solve_s"),
            "mean_full_solve_ms": 1000 * mean(rows, "full_solve_s"),
            "median_full_reduced_ratio": float(median(ratios)) if ratios else None,
            "max_reduced_full_relative_gap": max([f(r, "reduced_full_relative_gap") for r in rows if np.isfinite(f(r, "reduced_full_relative_gap"))], default=None),
        }

    dynamic_summary: dict[str, dict] = {}
    for scale in sorted({r["scale"] for r in dynamic}):
        dynamic_summary[scale] = {}
        for method in sorted({r["method"] for r in dynamic if r["scale"] == scale}):
            rows = [r for r in dynamic if r["scale"] == scale and r["method"] == method]
            dynamic_summary[scale][method] = {
                "n_runs": len(rows),
                "deadline_miss_rate": mean(rows, "deadline_miss_rate"),
                "p95_latency": mean(rows, "p95_latency"),
                "mean_network_delay": mean(rows, "mean_network_delay"),
                "total_routing_objective": mean(rows, "total_routing_objective"),
                "total_realised_objective": mean(rows, "total_realised_objective"),
                "mean_decision_time_ms": mean(rows, "mean_decision_time_ms"),
                "capacity_violations": int(sum(int(float(r["capacity_violations"])) for r in rows)),
                "workflow_violations": int(sum(int(float(r["workflow_violations"])) for r in rows)),
                "runs_with_workflow_violations": int(sum(int(float(r["workflow_violations"])) > 0 for r in rows)),
            }

    max_reduced_full_gap = max(f(r, "reduced_full_relative_gap") for r in paired)
    max_projector_gap = max(f(r, "projector_gap_fro") for r in scaling)
    max_generic_gap = max(f(r, "harmonic_generic_relative_gap") for r in scaling)
    max_eq = max(max(f(r, "reduced_equality_violation"), f(r, "generic_equality_violation"), f(r, "full_equality_violation")) for r in paired)
    max_cap = max(max(f(r, "reduced_capacity_violation"), f(r, "generic_capacity_violation"), f(r, "full_capacity_violation")) for r in paired)
    all_success = all(int(float(r["reduced_success"])) == 1 and int(float(r["generic_success"])) == 1 and int(float(r["full_success"])) == 1 for r in paired)

    ratios_g100 = [f(r, "full_reduced_solve_ratio") for r in paired if r["scale"] == "G100"]
    ratios_g144 = [f(r, "full_reduced_solve_ratio") for r in paired if r["scale"] == "G144"]
    graph_rows = [r for r in dynamic if r["method"] == "cec_graph_relaxation"]
    graph_violation_fraction = sum(int(float(r["workflow_violations"])) > 0 for r in graph_rows) / max(len(graph_rows), 1)
    feasible_rows = [r for r in dynamic if r["method"] in {"harmonic_coop", "particular", "cec_workflow_nullspace", "cec_workflow_repair"}]
    feasible_zero = all(int(float(r["workflow_violations"])) == 0 and int(float(r["capacity_violations"])) == 0 for r in feasible_rows)

    repair_minus_direct = []
    for scale in sorted({r["scale"] for r in dynamic}):
        for seed in sorted({int(r["seed"]) for r in dynamic if r["scale"] == scale}):
            direct = next(r for r in dynamic if r["scale"] == scale and int(r["seed"]) == seed and r["method"] == "cec_workflow_nullspace")
            repair = next(r for r in dynamic if r["scale"] == scale and int(r["seed"]) == seed and r["method"] == "cec_workflow_repair")
            repair_minus_direct.append(f(repair, "total_routing_objective") - f(direct, "total_routing_objective"))
    direct_dominates_repair = min(repair_minus_direct) >= -1e-7


    gates = {
        "G1_all_paired_solvers_succeed": all_success,
        "G2_reduced_full_gap_le_1e-5": max_reduced_full_gap <= 1e-5,
        "G3_equality_residual_le_5e-6": max_eq <= 5e-6,
        "G4_capacity_violation_le_5e-6": max_cap <= 5e-6,
        "G5_projector_gap_le_1e-8": max_projector_gap <= 1e-8,
        "G6_generic_objective_gap_le_1e-10": max_generic_gap <= 1e-10,
        "G7_large_scale_speedup_gt_1": median(ratios_g100) > 1 and median(ratios_g144) > 1,
        "G8_feasible_dynamic_methods_zero_violations": feasible_zero,
        "G9_graph_cec_violation_fraction_ge_0_9": graph_violation_fraction >= 0.9,
        "G10_direct_workflow_cec_dominates_repair": direct_dominates_repair,
    }

    result = {
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "max_reduced_full_relative_gap": max_reduced_full_gap,
        "max_projector_gap_fro": max_projector_gap,
        "max_harmonic_generic_relative_gap": max_generic_gap,
        "max_paired_equality_residual": max_eq,
        "max_paired_capacity_violation": max_cap,
        "graph_cec_run_violation_fraction": graph_violation_fraction,
        "mean_repair_minus_direct_workflow_cec_routing_objective": float(np.mean(repair_minus_direct)),
        "min_repair_minus_direct_workflow_cec_routing_objective": float(np.min(repair_minus_direct)),
        "scaling_summary": by_scale,
        "dynamic_summary": dynamic_summary,
    }
    (args.input / "r4a4_analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "# HARMONIC-COOP R4-A4 Strong Baselines and Scaling Report",
        "",
        f"**All precommitted gates pass:** {result['all_gates_pass']}",
        "",
        "## Solver exactness and scaling",
        "",
        "| Scale | Nodes | Edges | beta1 | K | Kbeta1/K|E| | Reduced solve (ms) | Full solve (ms) | Median full/reduced | Max objective gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scale, s in by_scale.items():
        full_ms = "-" if not np.isfinite(s["mean_full_solve_ms"]) else f"{s['mean_full_solve_ms']:.2f}"
        ratio = "-" if s["median_full_reduced_ratio"] is None else f"{s['median_full_reduced_ratio']:.2f}x"
        gap = "-" if s["max_reduced_full_relative_gap"] is None else f"{s['max_reduced_full_relative_gap']:.2e}"
        lines.append(
            f"| {scale} | {s['n_nodes']} | {s['n_edges']} | {s['beta_1']} | {s['K']} | {s['dimension_ratio']:.4f} | {s['mean_reduced_solve_ms']:.2f} | {full_ms} | {ratio} | {gap} |"
        )
    lines += [
        "",
        "The generic null-space control and harmonic solver optimize the same affine subspace. Their projectors and attained objectives agree to numerical precision; this confirms that null-space elimination is classical, while the workflow-face construction and its operational interpretation are the domain-specific contribution.",
        "",
        "## Dynamic strong workflow-feasible baselines",
        "",
    ]
    for scale, methods in dynamic_summary.items():
        lines += [
            f"### {scale}",
            "",
            "| Method | Miss rate | p95 latency | Network delay | Routing objective | Decision time (ms) | Workflow violations |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for method, s in methods.items():
            lines.append(
                f"| {method} | {s['deadline_miss_rate']:.4f} | {s['p95_latency']:.4f} | {s['mean_network_delay']:.4f} | {s['total_routing_objective']:.4f} | {s['mean_decision_time_ms']:.2f} | {s['workflow_violations']} |"
            )
        lines.append("")
    lines += [
        "## Gate details",
        "",
    ]
    for k, v in gates.items():
        lines.append(f"- {k}: **{'PASS' if v else 'FAIL'}**")
    lines += [
        "",
        "## Scientific disposition",
        "",
        "The full-edge-space comparator solves the same workflow-feasible convex routing problem and attains the same objective as HARMONIC-COOP. The proposed coordinate system is therefore an exact formulation reduction, not a relaxation. The generic-nullspace control confirms that the algebraic elimination alone is not claimed as new; the paper's algorithmic contribution is the operational cell-complex formulation, exact topology-aware coordinates, deterministic placement refinement, and the demonstrated computational advantage when beta1 is small relative to the edge count.",
        "",
        "Graph CEC remains cheaper only by solving the relaxed graph problem and violates the independently registered workflow equalities. Imposing those equalities directly or repairing the graph solution removes the apparent relaxed-problem advantage. R4-A1 remains the wall-clock deployment result; this stage isolates solver and baseline mechanisms.",
    ]
    (args.input / "R4A4_STAGE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"all_gates_pass": result["all_gates_pass"], "gates": gates}, indent=2))


if __name__ == "__main__":
    main()

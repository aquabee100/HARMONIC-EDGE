from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from harmonic_coop.registered_environment import require_registered_environment

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
RESULTS = ROOT / "results" / "r4a8"
MANUSCRIPT = REPO / "manuscript" / "sections" / "results.tex"
REGISTRY = ROOT / "R4A8_PUBLISHED_BASELINE_REGISTRY.json"


def fmt4(x: float) -> str:
    return f"{float(x):.4f}"


def main() -> None:
    require_registered_environment("r4a8_release_audit.py")
    text = MANUSCRIPT.read_text(encoding="utf-8")
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    native = pd.read_csv(RESULTS / "r4a8_native_scope_summary.csv")
    feasible = pd.read_csv(RESULTS / "r4a8_workflow_feasible_summary.csv")
    scaling_seed = pd.read_csv(RESULTS / "scaling" / "r4a8_scaling_per_seed.csv")
    scaling_summary = pd.read_csv(RESULTS / "scaling" / "r4a8_scaling_summary.csv")
    r4a6 = json.loads((ROOT / "results" / "r4a6" / "r4a6_analysis.json").read_text())

    method_ids = [b["id"] for b in registry["baselines"]]
    method_names = [b["short_name"] for b in registry["baselines"]]

    gates: dict[str, bool] = {}
    gates["eight_distinct_registry_entries"] = len(method_ids) == len(set(method_ids)) == 8
    gates["eight_names_present_in_manuscript"] = all(name in text for name in method_names)
    gates["native_table_complete"] = all(
        ((native["scale"] == scale) & native["method"].isin(method_ids + ["harmonic_coop"])).sum() == 9
        for scale in ("N30", "N60")
    )
    gates["workflow_feasible_table_complete"] = all(
        ((feasible["scale"] == scale) & feasible["method"].isin(method_ids + ["harmonic_coop"])).sum() == 9
        for scale in ("N30", "N60")
    )


    printed_values = []
    for df, metrics in [
        (native, ["deadline_miss_rate", "p95_latency"]),
        (feasible, ["deadline_miss_rate", "p95_latency", "mean_network_delay"]),
    ]:
        for _, row in df.iterrows():
            for metric in metrics:
                printed_values.append(fmt4(row[metric]))
    gates["all_printed_baseline_values_present"] = all(value in text for value in printed_values)


    reconstructed_ok = True
    scaling_text_ok = True
    for _, row in scaling_summary.iterrows():
        scale = row["scale"]
        g = scaling_seed[scaling_seed["scale"] == scale].copy()
        ratios = g["full_solve_median_s"] / g["reduced_solve_median_s"]
        expected = {
            "n": len(g),
            "reduced_median_ms": float(1000.0 * np.median(g["reduced_solve_median_s"])),
            "full_median_ms": float(1000.0 * np.median(g["full_solve_median_s"])),
            "median_paired_ratio": float(np.median(ratios)),
            "min_paired_ratio": float(np.min(ratios)),
            "max_paired_ratio": float(np.max(ratios)),
            "ratio_of_medians": float(np.median(g["full_solve_median_s"]) / np.median(g["reduced_solve_median_s"])),
            "ratio_of_means": float(np.mean(g["full_solve_median_s"]) / np.mean(g["reduced_solve_median_s"])),
        }
        for key, value in expected.items():
            if not np.isclose(float(row[key]), value, rtol=1e-10, atol=1e-10):
                reconstructed_ok = False
        scaling_text_ok &= (
            f"{row['median_paired_ratio']:.2f}" in text
            and f"{row['min_paired_ratio']:.2f}" in text
            and f"{row['max_paired_ratio']:.2f}" in text
        )
    gates["scaling_reconstructs_from_per_seed_data"] = reconstructed_ok
    gates["scaling_table_values_present"] = bool(scaling_text_ok)
    gates["old_303_headline_removed"] = "303.23" not in text and "303.2" not in text
    gates["mixed_estimator_warning_present"] = "not the quotient" in text
    gates["no_monotone_scaling_law_claim"] = "prevents a scaling-law claim" in text

    gates["n30_floor_effect_disclosed"] = all(
        phrase in text
        for phrase in ["bounded at zero under a floor effect", "6 wins, 23 ties, and one loss"]
    )

    placement = r4a6["screened_global"]
    screening = r4a6["screening_benchmark"]
    gates["s9_s12_registry_matches_manuscript"] = all(
        phrase in text
        for phrase in [
            "97/100 instances",
            f"{100*placement['mean_relative_gap']:.4f}\\%",
            f"{100*placement['max_relative_gap']:.3f}\\%",
            f"{screening['mean_decision_speedup']:.2f}$\\times$",
            f"{screening['mean_complete_score_change_percent']:.4f}\\%",
        ]
    )

    gates["native_workflow_violations_exposed"] = bool((native[native.method != "harmonic_coop"].workflow_violations > 0).all())
    gates["constrained_workflow_and_capacity_safe"] = bool(
        (feasible.workflow_violations == 0).all() and (feasible.capacity_violations == 0).all()
    )
    h = feasible[feasible.method == "harmonic_coop"].set_index("scale")
    gates["harmonic_lowest_complete_score_both_scales"] = all(
        h.loc[scale, "total_realised_objective"]
        <= feasible[feasible.scale == scale].total_realised_objective.min() + 1e-12
        for scale in ("N30", "N60")
    )

    report = {
        "audit": "HARMONIC-COOP R4-A8 manuscript/result consistency audit",
        "gates": gates,
        "passed": int(sum(gates.values())),
        "total": len(gates),
        "all_passed": bool(all(gates.values())),
    }
    out = REPO / "audits" / "R4A8_RELEASE_AUDIT.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        raise SystemExit([name for name, passed in gates.items() if not passed])


if __name__ == "__main__":
    main()

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from harmonic_coop.registered_environment import require_registered_environment

ROOT = Path("results/r5a3")


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in list(r.items()):
            if k in {"scale", "method"}:
                continue
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def bootstrap_mean(values, seed=20260727, n=10000):
    x = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = np.mean(x[idx], axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main():
    require_registered_environment("r5a3_analyze.py")
    identity = read_csv(ROOT / "r5a3_identity_timing.csv")
    wall = read_csv(ROOT / "r5a3_wall_clock.csv")
    timing = {}
    identity_gates = {}
    for scale in ("N30", "N60"):
        for method in ("particular", "harmonic"):
            rr = [r for r in identity if r["scale"] == scale and r["method"] == method]
            key = f"{scale}_{method}"
            reductions = [1.0 - r["fast_decision_ms"] / r["legacy_decision_ms"] for r in rr]
            timing[key] = {
                "n": len(rr),
                "all_placement_identity": all(r["placement_identity"] == 1 for r in rr),
                "max_objective_gap": max(r["max_objective_gap"] for r in rr),
                "max_flow_gap": max(r["max_flow_gap"] for r in rr),
                "legacy_median_decision_ms": float(np.median([r["legacy_decision_ms"] for r in rr])),
                "fast_median_decision_ms": float(np.median([r["fast_decision_ms"] for r in rr])),
                "median_paired_speedup": float(np.median([r["decision_speedup"] for r in rr])),
                "mean_time_reduction": float(np.mean(reductions)),
                "median_legacy_solves": float(np.median([r["legacy_mean_solves"] for r in rr])),
                "median_fast_solves": float(np.median([r["fast_mean_solves"] for r in rr])),
                "zero_fast_violations": all(
                    r["fast_capacity_violations"] == 0 and r["fast_workflow_violations"] == 0
                    for r in rr
                ),
            }
            identity_gates[key] = {
                "placement_identity": timing[key]["all_placement_identity"],
                "objective_gap_le_1e_9": timing[key]["max_objective_gap"] <= 1e-9,
                "flow_gap_le_1e_8": timing[key]["max_flow_gap"] <= 1e-8,
                "median_reduction_ge_50pct": (
                    1.0 - timing[key]["fast_median_decision_ms"] / timing[key]["legacy_median_decision_ms"]
                ) >= 0.50,
                "zero_violations": timing[key]["zero_fast_violations"],
            }

    wall_effects = {}
    for scale in ("N30", "N60"):
        p = {int(r["seed"]): r for r in wall if r["scale"] == scale and r["method"] == "particular"}
        h = {int(r["seed"]): r for r in wall if r["scale"] == scale and r["method"] == "harmonic"}
        seeds = sorted(set(p) & set(h))
        effects = {}
        for metric in ("p95", "mean", "network_delay", "realised_score", "execution_p95"):
            vals = [(h[s][metric] - p[s][metric]) / max(abs(p[s][metric]), 1e-12) for s in seeds]
            effects[metric] = {
                "mean_relative_percent": 100.0 * float(np.mean(vals)),
                "ci95_percent": [100.0*x for x in bootstrap_mean(vals, seed=20260727 + len(metric))],
                "wins_ties_losses": [
                    int(sum(v < -1e-12 for v in vals)),
                    int(sum(abs(v) <= 1e-12 for v in vals)),
                    int(sum(v > 1e-12 for v in vals)),
                ],
            }
        miss = [h[s]["miss"] - p[s]["miss"] for s in seeds]
        effects["miss"] = {
            "mean_percentage_points": 100.0 * float(np.mean(miss)),
            "ci95_percentage_points": [100.0*x for x in bootstrap_mean(miss, seed=20260801)],
            "wins_ties_losses": [
                int(sum(v < -1e-12 for v in miss)),
                int(sum(abs(v) <= 1e-12 for v in miss)),
                int(sum(v > 1e-12 for v in miss)),
            ],
        }
        effects["decision_time"] = {
            "particular_mean_ms": float(np.mean([p[s]["decision_ms"] for s in seeds])),
            "harmonic_mean_ms": float(np.mean([h[s]["decision_ms"] for s in seeds])),
            "harmonic_minus_particular_ms": float(np.mean([h[s]["decision_ms"] - p[s]["decision_ms"] for s in seeds])),
        }
        effects["zero_violations"] = all(
            r["capacity_violations"] == 0 and r["workflow_violations"] == 0
            for r in wall if r["scale"] == scale
        )
        wall_effects[scale] = effects

    gates = {
        "all_identity_timing_gates": all(all(v.values()) for v in identity_gates.values()),
        "all_wall_runs_feasible": all(v["zero_violations"] for v in wall_effects.values()),
    }
    report = {
        "stage": "R5-A3 computation-layer acceleration",
        "timing_identity": timing,
        "identity_gates": identity_gates,
        "wall_clock_effects": wall_effects,
        "gates": gates,
        "passed": all(gates.values()),
    }
    (ROOT / "r5a3_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

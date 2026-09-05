"""Analyze the pre-registered Stage-5B confirmatory robustness campaign."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from harmonic_coop.statistics import (
    bootstrap_paired_difference,
    bootstrap_paired_relative,
)

from stage5b_configs import (
    ALPHA,
    FAILURE_NONINFERIORITY_MARGIN_ABS,
    MIN_NETWORK_GAIN_CELLS,
    MIN_P95_NONWORSE_CELLS,
    NETWORK_CELL_GAIN_TARGET_REL,
    P95_CELL_WORSENING_TOL_REL,
    SCENARIOS,
    SEEDS_BY_SCALE,
)
from harmonic_coop.registered_environment import require_registered_environment

METRICS = ("deadline_miss_rate", "p95_latency", "mean_latency", "mean_network_delay", "total_routing_objective")


def _f(v: str) -> float:
    return float(v)


def bootstrap_relative(a: np.ndarray, b: np.ndarray, n: int = 20000, seed: int = 11003) -> tuple[float, float, float]:
    """Mean paired per-seed relative change with paired bootstrap."""
    return bootstrap_paired_relative(a, b, n_boot=n, seed=seed)


def bootstrap_difference(a: np.ndarray, b: np.ndarray, n: int = 20000, seed: int = 22007) -> tuple[float, float, float]:
    """Mean paired absolute difference with paired bootstrap."""
    return bootstrap_paired_difference(a, b, n_boot=n, seed=seed)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    out = np.zeros(m)
    running = 0.0
    for rank, idx in enumerate(order):
        adjusted = min(1.0, (m - rank) * pvals[idx])
        running = max(running, adjusted)
        out[idx] = running
    return [float(x) for x in out]


def paired_one_sided_less(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    if np.allclose(d, 0.0):
        return 1.0
    return float(wilcoxon(d, alternative="less", zero_method="zsplit").pvalue)


def main() -> None:
    require_registered_environment("stage5b_analyze.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="stage5b_results/stage5b_confirmatory.csv")
    ap.add_argument("--output-dir", default="stage5b_results")
    args = ap.parse_args()

    rows = list(csv.DictReader(Path(args.input).open(newline="", encoding="utf-8")))
    if not rows:
        raise RuntimeError("empty results")
    if any(r["status"] != "ok" for r in rows):
        raise RuntimeError("failed rows present")

    keys = [
        (r["scale"], r["scenario"], r["method"], r["seed"], r["algorithm_hash"], r["config_hash"], r["release_hash"])
        for r in rows
    ]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate result keys")
    for field in ("algorithm_hash", "config_hash", "release_hash"):
        if len({r[field] for r in rows}) != 1:
            raise RuntimeError(f"mixed {field}")

    expected = {
        (scale, scenario, method, str(seed))
        for scale, seeds in SEEDS_BY_SCALE.items()
        for scenario in SCENARIOS
        for method in ("harmonic", "particular")
        for seed in seeds
    }
    observed = {(r["scale"], r["scenario"], r["method"], r["seed"]) for r in rows}
    if observed != expected:
        missing = sorted(expected - observed)[:20]
        extra = sorted(observed - expected)[:20]
        raise RuntimeError(f"coverage mismatch; missing={missing}, extra={extra}")

    summaries: list[dict] = []
    comparisons: list[dict] = []
    all_pairs: dict[str, list[tuple[float, float]]] = {m: [] for m in METRICS}

    for scale in SEEDS_BY_SCALE:
        for scenario in SCENARIOS:
            cell = [r for r in rows if r["scale"] == scale and r["scenario"] == scenario]
            for method in ("harmonic", "particular"):
                rr = [r for r in cell if r["method"] == method]
                summaries.append({
                    "scale": scale,
                    "scenario": scenario,
                    "method": method,
                    "n": len(rr),
                    **{m: float(np.mean([_f(r[m]) for r in rr])) for m in METRICS},
                    "mean_decision_time_ms": float(np.mean([_f(r["mean_decision_time_ms"]) for r in rr])),
                    "capacity_violations": int(sum(int(float(r["capacity_violations"])) for r in rr)),
                    "workflow_violations": int(sum(int(float(r["workflow_violations"])) for r in rr)),
                    "max_capacity_violation": float(max(_f(r["max_capacity_violation"]) for r in rr)),
                    "max_equality_violation": float(max(_f(r["max_equality_violation"]) for r in rr)),
                    "max_workflow_violation": float(max(_f(r["max_workflow_violation"]) for r in rr)),
                    "beta_1": float(np.mean([_f(r["beta_1"]) for r in rr])),
                })

            h = {int(r["seed"]): r for r in cell if r["method"] == "harmonic"}
            p = {int(r["seed"]): r for r in cell if r["method"] == "particular"}
            seeds = sorted(SEEDS_BY_SCALE[scale])
            for metric in METRICS:
                av = np.asarray([_f(h[s][metric]) for s in seeds])
                bv = np.asarray([_f(p[s][metric]) for s in seeds])
                all_pairs[metric].extend(zip(av.tolist(), bv.tolist()))
                if metric == "deadline_miss_rate":
                    effect, lo, hi = bootstrap_difference(av, bv, seed=1000 + len(comparisons))
                    effect_type = "absolute_difference"
                else:
                    effect, lo, hi = bootstrap_relative(av, bv, seed=1000 + len(comparisons))
                    effect_type = "mean_per_seed_relative_change"
                comparisons.append({
                    "scale": scale,
                    "scenario": scenario,
                    "metric": metric,
                    "n": len(seeds),
                    "harmonic_mean": float(np.mean(av)),
                    "particular_mean": float(np.mean(bv)),
                    "effect_type": effect_type,
                    "effect": effect,
                    "ci_low": lo,
                    "ci_high": hi,
                    "p_one_sided_less": paired_one_sided_less(av, bv),
                })


    for metric in METRICS:
        idxs = [i for i, c in enumerate(comparisons) if c["metric"] == metric]
        adjusted = holm([comparisons[i]["p_one_sided_less"] for i in idxs])
        for i, p_adj in zip(idxs, adjusted):
            comparisons[i]["p_holm"] = p_adj

    aggregates: list[dict] = []
    primary_p = []
    primary_names = []
    for metric in METRICS:
        pairs = all_pairs[metric]
        av = np.asarray([x for x, _ in pairs])
        bv = np.asarray([y for _, y in pairs])
        if metric == "deadline_miss_rate":
            effect, lo, hi = bootstrap_difference(av, bv, seed=7001)
            effect_type = "absolute_difference"
        else:
            effect, lo, hi = bootstrap_relative(av, bv, seed=7001 + len(aggregates))
            effect_type = "mean_per_seed_relative_change"
        p = paired_one_sided_less(av, bv)
        aggregates.append({
            "metric": metric,
            "n_pairs": len(av),
            "harmonic_mean": float(np.mean(av)),
            "particular_mean": float(np.mean(bv)),
            "effect_type": effect_type,
            "effect": effect,
            "ci_low": lo,
            "ci_high": hi,
            "p_one_sided_less": p,
        })
        if metric in ("p95_latency", "mean_network_delay"):
            primary_p.append(p)
            primary_names.append(metric)

    primary_adj = holm(primary_p)
    for name, adj in zip(primary_names, primary_adj):
        next(a for a in aggregates if a["metric"] == name)["p_holm_primary"] = adj

    feasibility_pass = all(
        s["capacity_violations"] == 0
        and s["workflow_violations"] == 0
        and s["max_capacity_violation"] <= 2e-6
        and s["max_equality_violation"] <= 2e-6
        and s["max_workflow_violation"] <= 2e-6
        for s in summaries
    )
    fail_agg = next(a for a in aggregates if a["metric"] == "deadline_miss_rate")
    p95_agg = next(a for a in aggregates if a["metric"] == "p95_latency")
    net_agg = next(a for a in aggregates if a["metric"] == "mean_network_delay")

    failure_noninferior = fail_agg["ci_high"] <= FAILURE_NONINFERIORITY_MARGIN_ABS
    p95_superior = p95_agg["ci_high"] < 0.0 and p95_agg["p_holm_primary"] < ALPHA
    network_superior = net_agg["ci_high"] < 0.0 and net_agg["p_holm_primary"] < ALPHA

    p95_cells = [c for c in comparisons if c["metric"] == "p95_latency"]
    net_cells = [c for c in comparisons if c["metric"] == "mean_network_delay"]
    p95_nonworse_cells = sum(c["effect"] <= P95_CELL_WORSENING_TOL_REL for c in p95_cells)
    network_gain_cells = sum(c["effect"] <= NETWORK_CELL_GAIN_TARGET_REL for c in net_cells)

    confirmatory_pass = (
        feasibility_pass
        and failure_noninferior
        and p95_superior
        and network_superior
        and p95_nonworse_cells >= MIN_P95_NONWORSE_CELLS
        and network_gain_cells >= MIN_NETWORK_GAIN_CELLS
    )

    payload = {
        "n_rows": len(rows),
        "n_paired_cases": 240,
        "algorithm_hash": rows[0]["algorithm_hash"],
        "config_hash": rows[0]["config_hash"],
        "release_hash": rows[0]["release_hash"],
        "summaries": summaries,
        "comparisons": comparisons,
        "aggregates": aggregates,
        "gates": {
            "feasibility_pass": feasibility_pass,
            "failure_noninferiority_pass": failure_noninferior,
            "failure_margin_absolute": FAILURE_NONINFERIORITY_MARGIN_ABS,
            "p95_superiority_pass": p95_superior,
            "network_delay_superiority_pass": network_superior,
            "p95_nonworse_cells": p95_nonworse_cells,
            "required_p95_nonworse_cells": MIN_P95_NONWORSE_CELLS,
            "network_gain_cells": network_gain_cells,
            "required_network_gain_cells": MIN_NETWORK_GAIN_CELLS,
            "stage5b_confirmatory_pass": confirmatory_pass,
        },
    }

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "stage5b_analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (outdir / "stage5b_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    with (outdir / "stage5b_paired_comparisons.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comparisons[0])); w.writeheader(); w.writerows(comparisons)
    with (outdir / "stage5b_aggregate_comparisons.csv").open("w", newline="", encoding="utf-8") as f:
        fields = sorted({k for a in aggregates for k in a})
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(aggregates)

    cell_map = {(c["scale"], c["scenario"], c["metric"]): c for c in comparisons}
    lines = [
        "# HARMONIC-COOP v3 — Stage 5B Confirmatory Robustness Report", "",
        "This campaign used untouched seeds 100--129, frozen before execution.", "",
        f"- Rows: **{len(rows)}/480**", f"- Paired scale-scenario-seed cases: **240**",
        f"- Algorithm hash: `{rows[0]['algorithm_hash']}`",
        f"- Configuration hash: `{rows[0]['config_hash']}`",
        f"- Release hash: `{rows[0]['release_hash']}`", "",
        "## Cell-level paired effects", "",
        "Failure is a paired absolute risk difference in percentage points. Other effects are means of per-seed relative changes.", "",
        "| Scale | Scenario | Failure difference | p95 change | Network-delay change | Routing-objective change |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for scale in SEEDS_BY_SCALE:
        for scenario in SCENARIOS:
            fd = cell_map[(scale, scenario, "deadline_miss_rate")]["effect"]
            p95 = cell_map[(scale, scenario, "p95_latency")]["effect"]
            net = cell_map[(scale, scenario, "mean_network_delay")]["effect"]
            obj = cell_map[(scale, scenario, "total_routing_objective")]["effect"]
            lines.append(f"| {scale} | {scenario} | {100*fd:+.2f} pp | {100*p95:+.2f}% | {100*net:+.2f}% | {100*obj:+.2f}% |")

    lines += ["", "## Aggregate confirmatory effects", ""]
    for a in aggregates:
        unit = "pp" if a["metric"] == "deadline_miss_rate" else "%"
        mult = 100
        lines.append(
            f"- **{a['metric']}**: {mult*a['effect']:+.3f} {unit}; "
            f"95% CI [{mult*a['ci_low']:+.3f}, {mult*a['ci_high']:+.3f}] {unit}; "
            f"one-sided p={a['p_one_sided_less']:.6g}."
        )

    g = payload["gates"]
    lines += [
        "", "## Pre-registered gate", "",
        f"- Feasibility: **{'PASS' if g['feasibility_pass'] else 'FAIL'}**",
        f"- Failure noninferiority, upper CI <= +1 pp: **{'PASS' if g['failure_noninferiority_pass'] else 'FAIL'}**",
        f"- Aggregate p95 superiority: **{'PASS' if g['p95_superiority_pass'] else 'FAIL'}**",
        f"- Aggregate network-delay superiority: **{'PASS' if g['network_delay_superiority_pass'] else 'FAIL'}**",
        f"- p95 non-worse cells: **{g['p95_nonworse_cells']}/8** (required {g['required_p95_nonworse_cells']})",
        f"- network-delay gain cells: **{g['network_gain_cells']}/8** (required {g['required_network_gain_cells']})",
        f"- **Stage 5B confirmatory robustness: {'PASS' if g['stage5b_confirmatory_pass'] else 'FAIL'}**",
    ]
    (outdir / "STAGE5B_CONFIRMATORY_ROBUSTNESS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload["gates"], indent=2))


if __name__ == "__main__":
    main()

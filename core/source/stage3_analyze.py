"""Paired analysis for corrected HARMONIC-COOP v3 experiments."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from harmonic_coop.statistics import (
    bootstrap_paired_difference,
    bootstrap_paired_relative,
)

from stage3_configs import METHODS, config_hash
from harmonic_coop.registered_environment import require_registered_environment

REPORT_METRICS = (
    "deadline_miss_rate",
    "p95_latency",
    "mean_latency",
    "mean_network_delay",
    "p95_network_delay",
    "mean_compute_wait",
    "total_objective",
    "total_routing_objective",
    "total_routing_gain",
    "mean_decision_time_ms",
)
PRIMARY_METRICS = ("deadline_miss_rate", "p95_latency")


def read_rows(result_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(result_dir.glob("stage3_*.csv")):
        if path.name.startswith("stage3_oracle"):
            continue
        with path.open(newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        raise RuntimeError("no Stage-3 CSV rows found")
    keys = [
        (
            r["scale"], r["load"], r["overlap"], r["method"], r["seed"],
            r["config_hash"], r["release_hash"],
        )
        for r in rows
    ]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate experiment keys detected")
    if {r["config_hash"] for r in rows} != {config_hash()}:
        raise RuntimeError("mixed or stale configuration hashes")
    release_hashes_by_scale = {}
    for scale in sorted({r["scale"] for r in rows}):
        hashes = {r["release_hash"] for r in rows if r["scale"] == scale}
        if len(hashes) != 1:
            raise RuntimeError(f"mixed release hashes within {scale}")
        release_hashes_by_scale[scale] = next(iter(hashes))
    return rows


def complete_rows(rows: list[dict]) -> tuple[list[dict], dict]:
    ok = [r for r in rows if r.get("status") == "ok"]
    required = set(r["method"] for r in ok)
    if not {"harmonic", "particular"}.issubset(required):
        raise RuntimeError("harmonic and particular methods are required")
    by = defaultdict(set)
    for r in ok:
        by[(r["scale"], float(r["load"]), r["overlap"], int(r["seed"]))].add(r["method"])

    complete_keys = {k for k, methods in by.items() if methods == required}
    clean = [
        r for r in ok
        if (r["scale"], float(r["load"]), r["overlap"], int(r["seed"])) in complete_keys
    ]
    return clean, {
        "raw_rows": len(rows),
        "ok_rows": len(ok),
        "methods": sorted(required),
        "complete_paired_blocks": len(complete_keys),
        "complete_rows": len(clean),
        "incomplete_blocks": len(by) - len(complete_keys),
    }


def paired_arrays(rows, scale, load, overlap, a, b, metric):
    vals = defaultdict(dict)
    for r in rows:
        if r["scale"] == scale and float(r["load"]) == load and r["overlap"] == overlap:
            vals[int(r["seed"])][r["method"]] = float(r[metric])
    seeds = sorted(s for s, d in vals.items() if a in d and b in d)
    return np.array([vals[s][a] for s in seeds]), np.array([vals[s][b] for s in seeds]), seeds


def bootstrap_relative(a, b, n_boot=20000, seed=20260722):
    if len(a) == 0:
        return np.nan, np.nan, np.nan
    return bootstrap_paired_relative(a, b, n_boot=n_boot, seed=seed)


def bootstrap_difference(a, b, n_boot=20000, seed=20260722):
    if len(a) == 0:
        return np.nan, np.nan, np.nan
    return bootstrap_paired_difference(a, b, n_boot=n_boot, seed=seed)


def paired_p(a, b):
    d = a - b
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def holm(ps):
    m = len(ps)
    order = np.argsort(ps)
    out = np.ones(m)
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * ps[idx])
        running = max(running, adj)
        out[idx] = running
    return out.tolist()


def analyze(rows):
    clean, coverage = complete_rows(rows)
    cells = sorted({(r["scale"], float(r["load"]), r["overlap"]) for r in clean})
    methods = coverage["methods"]
    summaries = []
    tests = []
    for scale, load, overlap in cells:
        cell = [r for r in clean if r["scale"] == scale and float(r["load"]) == load and r["overlap"] == overlap]
        for method in methods:
            mr = [r for r in cell if r["method"] == method]
            if not mr:
                continue
            rec = {"scale": scale, "load": load, "overlap": overlap, "method": method, "n": len(mr)}
            for metric in REPORT_METRICS:
                rec[metric] = float(np.mean([float(r[metric]) for r in mr]))
            rec["workflow_violations"] = int(sum(int(float(r["workflow_violations"])) for r in mr))
            rec["capacity_violations"] = int(sum(int(float(r["capacity_violations"])) for r in mr))
            summaries.append(rec)

        for baseline in [m for m in ("particular", "graph_shortest") if m in methods]:
            for metric in REPORT_METRICS:
                a, b, seeds = paired_arrays(clean, scale, load, overlap, "harmonic", baseline, metric)
                if metric == "deadline_miss_rate" or np.any(np.abs(b) <= 1e-12):
                    point, lo, hi = bootstrap_difference(a, b)
                    effect_type = "absolute_difference"
                else:
                    point, lo, hi = bootstrap_relative(a, b)
                    effect_type = "mean_per_seed_relative_change"
                tests.append({
                    "scale": scale, "load": load, "overlap": overlap,
                    "comparison": f"harmonic_vs_{baseline}", "metric": metric,
                    "n": len(seeds), "effect": point, "effect_type": effect_type,
                    "ci_low": lo, "ci_high": hi, "p_raw": paired_p(a, b),
                })
    adjusted = holm([t["p_raw"] for t in tests])
    for t, p in zip(tests, adjusted):
        t["p_holm"] = p

    primary = [
        t for t in tests
        if t["comparison"] == "harmonic_vs_particular"
        and t["metric"] in PRIMARY_METRICS
        and t["load"] >= 1.0
    ]
    bycell = defaultdict(dict)
    for t in primary:
        bycell[(t["scale"], t["load"], t["overlap"])][t["metric"]] = t
    successful = []
    for cell, d in bycell.items():
        if set(d) != set(PRIMARY_METRICS):
            continue
        fail, p95 = d["deadline_miss_rate"], d["p95_latency"]
        qos = (
            fail["effect"] <= -0.01 and p95["effect"] <= 0.02
        ) or (
            p95["effect"] <= -0.01 and fail["effect"] <= 0.002
        )


        sig = fail["p_raw"] < 0.05 or p95["p_raw"] < 0.05
        if qos and sig:
            successful.append(cell)

    valid = [r for r in clean if r["method"] in ("harmonic", "particular")]
    feasibility = all(
        int(float(r["capacity_violations"])) == 0
        and int(float(r["workflow_violations"])) == 0
        and float(r["max_equality_violation"]) <= 3e-6
        for r in valid
    )
    return {
        "coverage": coverage,
        "summaries": summaries,
        "tests": tests,
        "gates": {
            "feasibility": feasibility,
            "qos_usefulness": bool(successful),
            "successful_cells": [list(x) for x in successful],
        },
    }


def render(report):
    c = report["coverage"]
    lines = [
        "# HARMONIC-COOP v3 Corrected Viability Report", "",
        "## Coverage", "",
        f"- Raw rows: {c['raw_rows']}",
        f"- Complete paired rows: {c['complete_rows']}",
        f"- Complete paired blocks: {c['complete_paired_blocks']}",
        f"- Incomplete blocks: {c['incomplete_blocks']}",
        f"- Methods: {', '.join(c['methods'])}", "",
        "## Cell means", "",
        "|Scale|Load|Overlap|Method|n|Failure|p95|Mean latency|Mean network|Routing objective|Routing gain|Decision ms|",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report["summaries"]:
        lines.append(
            f"|{s['scale']}|{s['load']:.1f}|{s['overlap']}|{s['method']}|{s['n']}|"
            f"{s['deadline_miss_rate']:.4f}|{s['p95_latency']:.4f}|{s['mean_latency']:.4f}|"
            f"{s['mean_network_delay']:.4f}|{s['total_routing_objective']:.3f}|"
            f"{s['total_routing_gain']:.3f}|{s['mean_decision_time_ms']:.3f}|"
        )
    lines += ["", "## Paired comparisons", "", "Negative effects favour HARMONIC-COOP. Deadline misses use paired percentage-point differences; continuous outcomes use the mean per-seed relative change.", "",
              "|Scale|Load|Overlap|Comparison|Metric|n|Change|95% CI|Raw p|Holm p|",
              "|---|---:|---|---|---|---:|---:|---:|---:|---:|"]
    for t in report["tests"]:
        if t["metric"] not in ("deadline_miss_rate", "p95_latency", "mean_latency", "mean_network_delay", "total_routing_objective", "mean_decision_time_ms"):
            continue
        unit = "pp" if t["effect_type"] == "absolute_difference" else "%"
        lines.append(
            f"|{t['scale']}|{t['load']:.1f}|{t['overlap']}|{t['comparison']}|{t['metric']}|{t['n']}|"
            f"{100*t['effect']:.2f} {unit}|[{100*t['ci_low']:.2f}, {100*t['ci_high']:.2f}] {unit}|"
            f"{t['p_raw']:.4g}|{t['p_holm']:.4g}|"
        )
    g = report["gates"]
    lines += ["", "## Gates", "",
              f"- Feasibility: **{'PASS' if g['feasibility'] else 'FAIL'}**",
              f"- QoS usefulness over matched workflow-feasible particular flow: **{'PASS' if g['qos_usefulness'] else 'FAIL'}**",
              f"- Successful cells: `{g['successful_cells']}`", ""]
    return "\n".join(lines)


def main():
    require_registered_environment("stage3_analyze.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-dir", default="stage3_results")
    args = ap.parse_args()
    result_dir = Path(args.result_dir)
    report = analyze(read_rows(result_dir))
    (result_dir / "stage3_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = render(report)
    (result_dir / "STAGE3_V3_CORRECTED_REPORT.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

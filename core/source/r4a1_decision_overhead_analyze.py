"""Analyze the paired R4-A1 wall-clock overhead campaign."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from harmonic_coop.registered_environment import require_registered_environment

METRICS = {
    "execution_deadline_miss_rate": "pp",
    "execution_p95_latency": "relative",
    "execution_mean_latency": "relative",
    "wall_deadline_miss_rate": "pp",
    "wall_p95_latency": "relative",
    "wall_mean_latency": "relative",
}


def effect(h: np.ndarray, p: np.ndarray, kind: str) -> np.ndarray:
    if kind == "pp":
        return 100.0 * (h - p)
    return 100.0 * (h - p) / np.maximum(np.abs(p), 1e-12)


def ci_mean(x: np.ndarray, seed: int = 4401, B: int = 20000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    means = np.mean(x[rng.integers(0, n, size=(B, n))], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    require_registered_environment("r4a1_decision_overhead_analyze.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/r4a1_decision_overhead.csv")
    ap.add_argument("--json", default="results/r4a1_decision_overhead_analysis.json")
    ap.add_argument("--report", default="results/R4A1_DECISION_OVERHEAD_REPORT.md")
    args = ap.parse_args()
    df = pd.read_csv(args.input)
    if set(df.status) != {"ok"}:
        raise RuntimeError("campaign contains failed rows")
    if df.duplicated(["scale", "method", "seed"]).any():
        raise RuntimeError("duplicate campaign keys")

    results: dict = {"campaign": {"rows": len(df), "seeds_per_scale": 30}, "scales": {}}
    report = [
        "# R4-A1 Decision-Overhead Gate",
        "",
        "The online timeline includes the measured batch decision barrier. The harmonic basis is precomputed once per static topology and reported separately.",
        "",
    ]
    for scale in sorted(df.scale.unique()):
        sub = df[df.scale == scale]
        wide = {m: sub[sub.method == m].set_index("seed").sort_index() for m in ("particular", "harmonic")}
        if not wide["particular"].index.equals(wide["harmonic"].index):
            raise RuntimeError(f"unpaired seeds for {scale}")
        sr = {"n_pairs": len(wide["particular"]), "effects": {}}
        report += [f"## {scale}", "", "| Metric | Mean effect | 95% paired bootstrap CI | W/T/L |", "|---|---:|---:|---:|"]
        for i, (metric, kind) in enumerate(METRICS.items()):
            p = wide["particular"][metric].to_numpy(float)
            h = wide["harmonic"][metric].to_numpy(float)
            e = effect(h, p, kind)
            lo, hi = ci_mean(e, seed=4401 + i + (30 if scale == "N60" else 0))
            tol = 1e-12
            wins = int(np.sum(e < -tol))
            ties = int(np.sum(np.abs(e) <= tol))
            losses = int(np.sum(e > tol))
            unit = "pp" if kind == "pp" else "%"
            sr["effects"][metric] = {
                "mean": float(np.mean(e)), "ci_low": lo, "ci_high": hi,
                "wins": wins, "ties": ties, "losses": losses, "unit": unit,
            }
            report.append(f"| {metric} | {np.mean(e):.4f} {unit} | [{lo:.4f}, {hi:.4f}] {unit} | {wins}/{ties}/{losses} |")
        hp = wide["harmonic"]
        pp = wide["particular"]
        timing = {
            "harmonic_mean_decision_ms": float(hp.mean_decision_time_ms.mean()),
            "particular_mean_decision_ms": float(pp.mean_decision_time_ms.mean()),
            "incremental_mean_decision_ms": float((hp.mean_decision_time_ms - pp.mean_decision_time_ms).mean()),
            "harmonic_p95_batch_decision_ms_mean": float(hp.p95_decision_time_ms.mean()),
            "harmonic_mean_basis_ms": float(hp.basis_time_ms.mean()),
            "harmonic_mean_routing_solve_ms": float(hp.mean_routing_solve_time_ms.mean()),
        }
        sr["timing"] = timing
        sr["feasibility"] = {
            "capacity_violations": int(sub.capacity_violations.sum()),
            "workflow_violations": int(sub.workflow_violations.sum()),
            "max_capacity_violation": float(sub.max_capacity_violation.max()),
            "max_equality_violation": float(sub.max_equality_violation.max()),
        }


        wall_p95 = sr["effects"]["wall_p95_latency"]
        sr["gate_pass"] = bool(
            wall_p95["mean"] < 0.0
            and sr["feasibility"]["capacity_violations"] == 0
            and sr["feasibility"]["workflow_violations"] == 0
        )
        results["scales"][scale] = sr
        report += [
            "",
            f"Mean online decision time: harmonic **{timing['harmonic_mean_decision_ms']:.2f} ms**, particular **{timing['particular_mean_decision_ms']:.2f} ms**.",
            f"Wall-clock p95 gate: **{'PASS' if sr['gate_pass'] else 'FAIL'}**.",
            "",
        ]
    results["overall_gate_pass"] = all(v["gate_pass"] for v in results["scales"].values())
    report += ["## Overall", "", f"R4-A1 gate: **{'PASS' if results['overall_gate_pass'] else 'FAIL'}**.", ""]
    Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    Path(args.report).write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

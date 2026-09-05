"""Analyze a complete Stage-5C confirmatory campaign.

The script rejects duplicates, incomplete paired blocks, mixed release hashes,
and feasibility violations before producing any superiority claim.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import math
import numpy as np
from scipy.stats import wilcoxon
from harmonic_coop.registered_environment import require_registered_environment

EXPECTED_SEEDS = tuple(range(300, 330))
EXPECTED_METHODS = ("particular", "harmonic")
EXPECTED_SCALES = ("N30", "N60")
EXPECTED_PAYLOADS = (0.75, 1.0, 1.25)


def bootstrap_ci(values: np.ndarray, fn, seed: int = 20260722, n: int = 20000):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        sample = values[rng.integers(0, len(values), len(values))]
        vals.append(fn(sample))
    return tuple(float(x) for x in np.percentile(vals, [2.5, 97.5]))


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    out = np.empty(len(pvals), dtype=float)
    running = 0.0
    m = len(pvals)
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * pvals[idx])
        running = max(running, adj)
        out[idx] = running
    return out.tolist()


def main() -> None:
    require_registered_environment("stage5c_analyze.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="stage5c_confirmatory")
    ap.add_argument("--output", default="stage5c_confirmatory/STAGE5C_TRACE_REPORT.md")
    args = ap.parse_args()

    rows = []
    for path in sorted(Path(args.input_dir).glob("stage5c_*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        raise RuntimeError("no Stage-5C result rows found")
    if any(r.get("status") != "ok" for r in rows):
        raise RuntimeError("campaign contains failed rows")

    keys = [
        (r["scale"], int(r["seed"]), r["method"], float(r["payload_multiplier"]))
        for r in rows
    ]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate result keys")
    releases = {r["release_hash"] for r in rows}
    configs = {r["config_hash"] for r in rows}
    if len(releases) != 1 or len(configs) != 1:
        raise RuntimeError("mixed configuration or release hashes")

    expected = {
        (s, seed, method, payload)
        for s in EXPECTED_SCALES
        for seed in EXPECTED_SEEDS
        for method in EXPECTED_METHODS
        for payload in EXPECTED_PAYLOADS
    }
    missing = expected - set(keys)
    extra = set(keys) - expected
    if missing or extra:
        raise RuntimeError(f"incomplete campaign: missing={len(missing)}, extra={len(extra)}")

    max_cap = max(float(r["max_capacity_violation"]) for r in rows)
    max_wf = max(float(r["max_workflow_violation"]) for r in rows)
    max_eq = max(float(r["max_equality_violation"]) for r in rows)
    if max_cap > 2e-6 or max_wf > 2e-6 or max_eq > 2e-6:
        raise RuntimeError("feasibility gate failed")

    by = {(r["scale"], int(r["seed"]), r["method"], float(r["payload_multiplier"])): r for r in rows}
    lines = [
        "# HARMONIC-COOP Stage 5C — Alibaba Trace Confirmatory Report",
        "",
        f"- Release hash: `{next(iter(releases))}`",
        f"- Configuration hash: `{next(iter(configs))}`",
        f"- Runs: {len(rows)}/360",
        f"- Maximum capacity violation: {max_cap:.3e}",
        f"- Maximum workflow violation: {max_wf:.3e}",
        f"- Maximum equality residual: {max_eq:.3e}",
        "",
        "## Central payload condition",
        "",
        "| Scale | Failure difference | p95 change | Network-delay change |",
        "|---|---:|---:|---:|",
    ]

    primary_p = []
    results = []
    for scale in EXPECTED_SCALES:
        pairs = []
        for seed in EXPECTED_SEEDS:
            p = by[(scale, seed, "particular", 1.0)]
            h = by[(scale, seed, "harmonic", 1.0)]
            pairs.append((p, h))
        fail = np.array([float(h["deadline_miss_rate"]) - float(p["deadline_miss_rate"]) for p, h in pairs])
        p95_rel = np.array([(float(h["p95_latency"]) - float(p["p95_latency"])) / float(p["p95_latency"]) for p, h in pairs])
        net_rel = np.array([(float(h["mean_network_delay"]) - float(p["mean_network_delay"])) / float(p["mean_network_delay"]) for p, h in pairs])
        p_p95 = float(wilcoxon(p95_rel, alternative="less", zero_method="wilcox").pvalue)
        p_net = float(wilcoxon(net_rel, alternative="less", zero_method="wilcox").pvalue)
        primary_p.extend([p_p95, p_net])
        results.append((scale, fail, p95_rel, net_rel, p_p95, p_net))
        lines.append(f"| {scale} | {100*np.mean(fail):+.3f} pp | {100*np.mean(p95_rel):+.3f}% | {100*np.mean(net_rel):+.3f}% |")

    adjusted = holm(primary_p)
    lines += ["", "## Paired uncertainty and tests", ""]
    ai = 0
    all_pass = True
    for scale, fail, p95_rel, net_rel, p_p95, p_net in results:
        fail_ci = bootstrap_ci(fail, np.mean)
        p95_ci = bootstrap_ci(p95_rel, np.mean)
        net_ci = bootstrap_ci(net_rel, np.mean)
        adj_p95, adj_net = adjusted[ai], adjusted[ai + 1]; ai += 2
        fail_noninferior = fail_ci[1] <= 0.01
        p95_superior = adj_p95 < 0.05 and np.mean(p95_rel) < 0
        net_superior = adj_net < 0.05 and np.mean(net_rel) < 0
        all_pass &= fail_noninferior and p95_superior and net_superior
        lines += [
            f"### {scale}",
            "",
            f"- Failure difference: {100*np.mean(fail):+.3f} pp, 95% CI [{100*fail_ci[0]:+.3f}, {100*fail_ci[1]:+.3f}] pp.",
            f"- p95 change: {100*np.mean(p95_rel):+.3f}%, 95% CI [{100*p95_ci[0]:+.3f}%, {100*p95_ci[1]:+.3f}%], Holm p={adj_p95:.4g}.",
            f"- Network-delay change: {100*np.mean(net_rel):+.3f}%, 95% CI [{100*net_ci[0]:+.3f}%, {100*net_ci[1]:+.3f}%], Holm p={adj_net:.4g}.",
            "",
        ]

    lines += [
        "## Confirmatory gate",
        "",
        f"**{'PASS' if all_pass else 'FAIL'}**",
        "",
        "The gate requires zero feasibility violations, failure noninferiority, and significant p95 and mean-network-delay superiority at both scales in the central payload condition.",
        "",
        "## Payload sensitivity",
        "",
        "| Scale | Payload | p95 change | Network-delay change |",
        "|---|---:|---:|---:|",
    ]
    for scale in EXPECTED_SCALES:
        for payload in (0.75, 1.25):
            rel_p95=[]; rel_net=[]
            for seed in EXPECTED_SEEDS:
                p=by[(scale,seed,"particular",payload)]; h=by[(scale,seed,"harmonic",payload)]
                rel_p95.append((float(h["p95_latency"])-float(p["p95_latency"]))/float(p["p95_latency"]))
                rel_net.append((float(h["mean_network_delay"])-float(p["mean_network_delay"]))/float(p["mean_network_delay"]))
            lines.append(f"| {scale} | {payload:.2f} | {100*np.mean(rel_p95):+.3f}% | {100*np.mean(rel_net):+.3f}% |")

    Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()

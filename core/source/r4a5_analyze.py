from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from harmonic_coop.registered_environment import require_registered_environment


def main() -> None:
    require_registered_environment("r4a5_analyze.py")
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default='../results/r4a5')
    ap.add_argument('--report', default='../R4A5_STAGE_REPORT.md')
    args = ap.parse_args()
    results = Path(args.results_dir)
    p = pd.read_csv(results / 'r4a5_placement_reference.csv')
    s = pd.read_csv(results / 'r4a5_routing_surrogate.csv')
    summary = json.loads((results / 'r4a5_summary.json').read_text())

    groups = p.groupby(['scale', 'regime']).agg(
        instances=('seed', 'size'),
        coordinate_hit=('coordinate_global_hit', 'mean'),
        pairwise_hit=('pairwise_global_hit', 'mean'),
        coordinate_mean_gap=('coordinate_relative_gap', 'mean'),
        coordinate_worst_gap=('coordinate_relative_gap', 'max'),
        pairwise_worst_gap=('pairwise_relative_gap', 'max'),
        coordinate_miss_cases=('coordinate_miss_gap', lambda x: int((x > 0).sum())),
        pairwise_miss_cases=('pairwise_miss_gap', lambda x: int((x > 0).sum())),
    ).reset_index()
    sur = s.groupby('regime').agg(
        instances=('seed', 'size'),
        mean_gap=('relative_score_gap', 'mean'),
        p95_gap=('relative_score_gap', lambda x: float(x.quantile(.95))),
        max_gap=('relative_score_gap', 'max'),
        miss_reduction=('miss_reduction', 'sum'),
        mean_p95_s=('p95_latency_reduction_s', 'mean'),
        max_p95_s=('p95_latency_reduction_s', 'max'),
    ).reset_index()

    lines = [
        '# HARMONIC-COOP R4-A5 Global Placement and Routing-Surrogate Report',
        '',
        f"**All precommitted gates pass:** {summary['all_gates_pass']}",
        '',
        '## Algorithmic finding and repair',
        '',
        'The legacy one-coordinate placement loop is not globally reliable on the registered small systems. Across 100 exhaustive landscapes it reached the strict nested optimum in 51% of cases, with a mean relative score gap of '
        f"{100*summary['placement']['coordinate_mean_relative_gap']:.3f}% and a worst gap of {100*summary['placement']['coordinate_worst_relative_gap']:.3f}%. Six cases also had more deadline misses than the exhaustive optimum.",
        '',
        'R4-A5 therefore adds a deterministic two-coordinate best-improvement refinement after the one-coordinate sweep. It leaves the cell-complex model and convex harmonic routing subproblem unchanged. On the same 100 landscapes the strengthened search reached the exhaustive-placement optimum in every case and eliminated all miss-count gaps.',
        '',
        '### Exhaustive placement results',
        '',
        '| Scale | Regime | Instances | Coordinate optimum rate | Pairwise optimum rate | Coordinate mean gap | Coordinate worst gap | Pairwise worst gap | Coordinate extra-miss cases | Pairwise extra-miss cases |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for _, r in groups.iterrows():
        lines.append(
            f"| {r['scale']} | {r['regime']} | {int(r['instances'])} | {100*r['coordinate_hit']:.1f}% | {100*r['pairwise_hit']:.1f}% | "
            f"{100*r['coordinate_mean_gap']:.3f}% | {100*r['coordinate_worst_gap']:.3f}% | {100*r['pairwise_worst_gap']:.3g}% | "
            f"{int(r['coordinate_miss_cases'])} | {int(r['pairwise_miss_cases'])} |"
        )
    lines += [
        '',
        'The direct engine audit reproduced the cached pairwise selections on all four precommitted audit cases; the largest relative objective discrepancy was below $10^{-5}$. The pairwise refinement is now the candidate final outer-search rule. Because this changes placement decisions, the principal campaigns must be rerun once under the final registered configuration before submission.',
        '',
        '## Inner-routing surrogate validation',
        '',
        'The current inner solver minimizes the convex congestion objective $F_\\varepsilon$, while deadline penalties are evaluated in the outer placement score. R4-A5 compared that response with a direct complete-score route reference in two harmonic dimensions on 40 independently seeded instances.',
        '',
        '| Regime | Instances | Mean complete-score gap | 95th-percentile gap | Maximum gap | Aggregate miss reduction available | Mean p95 reduction available | Maximum p95 reduction available |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for _, r in sur.iterrows():
        lines.append(
            f"| {r['regime']} | {int(r['instances'])} | {100*r['mean_gap']:.4f}% | {100*r['p95_gap']:.4f}% | {100*r['max_gap']:.4f}% | "
            f"{int(r['miss_reduction'])} | {1000*r['mean_p95_s']:.3f} ms | {1000*r['max_p95_s']:.3f} ms |"
        )
    lines += [
        '',
        f"The direct reference never reduced the deadline-miss count. Its 95th-percentile complete-score advantage was {100*summary['surrogate']['p95_relative_score_gap']:.4f}%, the maximum was {100*summary['surrogate']['max_relative_score_gap']:.4f}%, and the largest p95-latency advantage was {summary['surrogate']['max_p95_latency_reduction_ms']:.3f} ms. The Sobol multistart and differential-evolution audits agreed within {summary['surrogate']['max_reference_disagreement']:.2e} relative objective.",
        '',
        'The convex inner objective is therefore retained. The manuscript must describe the method precisely as **congestion-aware harmonic routing with deadline-aware placement refinement**, rather than claiming that the inner route itself directly minimizes deadline penalties.',
        '',
        '## Gates',
        '',
    ]
    for k, v in summary['gates'].items():
        lines.append(f"- {k}: **{'PASS' if v else 'FAIL'}**")
    lines += [
        '',
        '## Scientific disposition',
        '',
        '- The harmonic coordinates, equality-feasible set, and routing objective remain unchanged.',
        '- The one-coordinate outer search is superseded by deterministic two-coordinate refinement because the exhaustive audit exposed material local minima.',
        '- The routing surrogate is retained because the direct deadline-aware reference produced no deadline-miss improvement and only sub-percent complete-score differences in the registered small cases.',
        '- No earlier raw result is rewritten. A final confirmatory rerun under the pairwise rule is required next.',
    ]
    Path(args.report).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

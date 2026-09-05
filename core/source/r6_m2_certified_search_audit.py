from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from harmonic_coop.final_policy import r6_certified_policy_kwargs
from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance, make_engine
from harmonic_coop.registered_environment import require_registered_environment


def make_r6_engine(plant, kwargs, link_state, server_state, *, time_budget_s=None):
    merged = dict(kwargs)
    merged.update(r6_certified_policy_kwargs("harmonic", time_budget_s=time_budget_s))

    merged["routing_window"] = kwargs["routing_window"]
    merged["precomputed_harmonic"] = kwargs["precomputed_harmonic"]
    merged["backlog_cost"] = kwargs["backlog_cost"]
    return make_engine(
        plant, merged, link_state, server_state, candidate_pool=None
    )


def exact_evaluate(engine, tasks, placement, decision_time):
    def evaluate(
        p,
        warm_alpha=None,
        solver_tol=None,
        mode_override=None,
    ):
        return engine._evaluate(
            tasks,
            p,
            decision_time,
            warm_alpha=warm_alpha,
            solver_tol=solver_tol,
            mode_override=mode_override,
        )




    return engine._certified_exact_evaluate(tuple(placement), evaluate)


def node_checks(engine, tasks, cache, exact_values):
    nodes = [tuple(-1 for _ in tasks)]
    for k in range(len(tasks)):
        for server in cache.candidate_lists[k]:
            node = [-1 for _ in tasks]
            node[k] = int(server)
            nodes.append(tuple(node))

    bound_valid = True
    certificate_valid = True
    worst_excess = -np.inf
    checked = 0
    for node in nodes:
        completions = [
            value
            for placement, value in exact_values.items()
            if all(s < 0 or placement[k] == s for k, s in enumerate(node))
        ]
        state = engine._certified_admissible_servers(node, cache)
        if state is None:
            certificate_valid &= not completions
            continue
        residual, allowed = state
        queue_ok = engine._certified_queue_completion_feasible(
            node, cache, residual, allowed
        )
        invariant_ok = engine._certified_invariant_completion_feasible(
            node, cache, allowed
        )
        if not queue_ok or not invariant_ok:
            certificate_valid &= not completions
            continue
        lb = engine._certified_node_bound(node, cache, allowed)
        if completions:
            excess = lb - min(completions)
            worst_excess = max(worst_excess, excess)
            bound_valid &= excess <= 2e-6
            checked += 1
    if checked == 0:
        worst_excess = np.nan
    return bool(bound_valid), bool(certificate_valid), float(worst_excess), checked


def run(output_dir: Path, seed_start: int, n_seeds: int) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    spec = AuditSpec()
    rows = []

    for regime in REGIMES:
        for seed in range(seed_start, seed_start + n_seeds):
            plant, tasks, kwargs, link_state, server_state = build_instance(
                spec, seed, regime
            )
            tasks = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
            decision_time = max(t.arrival for t in tasks)

            oracle_engine = make_r6_engine(
                plant, kwargs, link_state, server_state
            )
            cache = oracle_engine._build_certified_pair_cache(
                tasks, decision_time
            )
            exact_values = {}
            exact_best = np.inf
            exact_place = None
            exact_ev = None
            t_oracle = perf_counter()
            for placement in itertools.product(*cache.candidate_lists):
                placement = tuple(int(x) for x in placement)
                ev = exact_evaluate(
                    oracle_engine, tasks, placement, decision_time
                )
                if not ev.feasible:
                    continue
                exact_values[placement] = float(ev.objective)
                if (
                    ev.objective < exact_best - 1e-7
                    or (
                        abs(ev.objective - exact_best) <= 1e-7
                        and (exact_place is None or placement < exact_place)
                    )
                ):
                    exact_best = float(ev.objective)
                    exact_place = placement
                    exact_ev = ev
            oracle_time = perf_counter() - t_oracle
            if exact_place is None or exact_ev is None:
                raise RuntimeError(f"no feasible oracle placement: {regime} {seed}")

            bound_valid, cert_valid, worst_excess, checked = node_checks(
                oracle_engine, tasks, cache, exact_values
            )

            certified_engine = make_r6_engine(
                plant, kwargs, link_state, server_state
            )
            t_search = perf_counter()
            batch = certified_engine.decide_batch(tasks)
            search_time = perf_counter() - t_search

            repeat_engine = make_r6_engine(
                plant, kwargs, link_state, server_state
            )
            repeat = repeat_engine.decide_batch(tasks)
            deterministic = (
                batch.placement == repeat.placement
                and abs(batch.objective - repeat.objective) <= 1e-9
                and batch.certified_expanded_nodes
                == repeat.certified_expanded_nodes
                and batch.certified_generated_nodes
                == repeat.certified_generated_nodes
                and batch.monotone_trace == repeat.monotone_trace
            )

            anytime_ok = True
            anytime_gap = np.nan
            if seed == seed_start:
                anytime_engine = make_r6_engine(
                    plant,
                    kwargs,
                    link_state,
                    server_state,
                    time_budget_s=1e-12,
                )
                anytime = anytime_engine.decide_batch(tasks)
                anytime_ok = bool(
                    anytime.certified_timed_out
                    and anytime.certified_lower_bound <= exact_best + 2e-6
                    and exact_best <= anytime.certified_upper_bound + 2e-4
                )
                anytime_gap = float(anytime.certified_relative_gap)

            total_placements = int(np.prod([len(x) for x in cache.candidate_lists]))
            placement_hit = batch.placement == exact_place
            objective_gap = (
                float(batch.objective) - exact_best
            ) / max(abs(exact_best), 1e-12)
            rows.append(
                {
                    "regime": regime,
                    "seed": seed,
                    "total_placements": total_placements,
                    "oracle_placement": ";".join(map(str, exact_place)),
                    "certified_placement": ";".join(map(str, batch.placement)),
                    "placement_hit": int(placement_hit),
                    "oracle_objective": exact_best,
                    "certified_objective": float(batch.objective),
                    "relative_objective_gap": objective_gap,
                    "bound_valid": int(bound_valid),
                    "feasibility_certificates_valid": int(cert_valid),
                    "worst_bound_excess": worst_excess,
                    "partial_nodes_checked": checked,
                    "deterministic": int(deterministic),
                    "anytime_certificate_valid": int(anytime_ok),
                    "anytime_relative_gap": anytime_gap,
                    "certified_optimal": int(batch.certified_optimal),
                    "certified_relative_gap": float(batch.certified_relative_gap),
                    "capacity_violation": float(batch.capacity_violation),
                    "equality_violation": float(batch.equality_violation),
                    "expanded_nodes": int(batch.certified_expanded_nodes),
                    "generated_nodes": int(batch.certified_generated_nodes),
                    "complete_evaluations": int(batch.certified_complete_evaluations),
                    "pruned_by_bound": int(batch.certified_pruned_by_bound),
                    "pruned_by_queue": int(batch.certified_pruned_by_queue),
                    "pruned_by_invariant": int(batch.certified_pruned_by_invariant),
                    "max_open_nodes": int(batch.certified_max_open_nodes),
                    "oracle_time_s": oracle_time,
                    "search_time_s": search_time,
                    "complete_evaluation_reduction_pct": 100.0
                    * (1.0 - batch.certified_complete_evaluations / total_placements),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "r6_m2_certified_search_rows.csv", index=False)

    summary = {
        "audit": "HARMONIC-COOP R6-M2 certified-search audit",
        "instances": int(len(df)),
        "placement_hits": int(df["placement_hit"].sum()),
        "all_placement_hits": bool(df["placement_hit"].all()),
        "all_bounds_valid": bool(df["bound_valid"].all()),
        "all_feasibility_certificates_valid": bool(
            df["feasibility_certificates_valid"].all()
        ),
        "all_deterministic": bool(df["deterministic"].all()),
        "all_anytime_certificates_valid": bool(
            df["anytime_certificate_valid"].all()
        ),
        "all_exact_mode_optimal": bool(df["certified_optimal"].all()),
        "max_capacity_violation": float(df["capacity_violation"].max()),
        "max_equality_violation": float(df["equality_violation"].max()),
        "max_relative_objective_gap": float(
            df["relative_objective_gap"].abs().max()
        ),
        "mean_complete_evaluation_reduction_pct": float(
            df["complete_evaluation_reduction_pct"].mean()
        ),
        "median_complete_evaluation_reduction_pct": float(
            df["complete_evaluation_reduction_pct"].median()
        ),
        "min_complete_evaluation_reduction_pct": float(
            df["complete_evaluation_reduction_pct"].min()
        ),
        "mean_search_time_s": float(df["search_time_s"].mean()),
        "mean_oracle_time_s": float(df["oracle_time_s"].mean()),
        "regimes": {},
    }
    for regime, group in df.groupby("regime"):
        summary["regimes"][regime] = {
            "instances": int(len(group)),
            "placement_hits": int(group["placement_hit"].sum()),
            "mean_complete_evaluation_reduction_pct": float(
                group["complete_evaluation_reduction_pct"].mean()
            ),
            "mean_expanded_nodes": float(group["expanded_nodes"].mean()),
            "mean_complete_evaluations": float(
                group["complete_evaluations"].mean()
            ),
            "mean_pruned_by_bound": float(group["pruned_by_bound"].mean()),
            "mean_pruned_by_queue": float(group["pruned_by_queue"].mean()),
            "mean_pruned_by_invariant": float(
                group["pruned_by_invariant"].mean()
            ),
        }

    passed = bool(
        summary["all_placement_hits"]
        and summary["all_bounds_valid"]
        and summary["all_feasibility_certificates_valid"]
        and summary["all_deterministic"]
        and summary["all_anytime_certificates_valid"]
        and summary["all_exact_mode_optimal"]
        and summary["max_capacity_violation"] <= 2e-6
        and summary["max_equality_violation"] <= 2e-7
    )
    summary["passed"] = passed
    (output_dir / "r6_m2_certified_search_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    lines = [
        "# HARMONIC-COOP R6-M2 Certified-Search Audit",
        "",
        f"**Status:** {'PASS' if passed else 'FAIL'}",
        "",
        f"- Exact placement agreement: {summary['placement_hits']}/{summary['instances']}",
        f"- All tested partial-node bounds admissible: {summary['all_bounds_valid']}",
        f"- All queue/invariant certificates safe: {summary['all_feasibility_certificates_valid']}",
        f"- Deterministic repeated traces: {summary['all_deterministic']}",
        f"- Anytime certificates valid: {summary['all_anytime_certificates_valid']}",
        f"- Mean complete-placement evaluation reduction: {summary['mean_complete_evaluation_reduction_pct']:.3f}%",
        f"- Minimum reduction across instances: {summary['min_complete_evaluation_reduction_pct']:.3f}%",
        f"- Maximum capacity violation: {summary['max_capacity_violation']:.3e}",
        f"- Maximum equality violation: {summary['max_equality_violation']:.3e}",
        "",
        "## Regime summary",
        "",
        "| Regime | Hits | Mean exact-evaluation reduction | Mean bound prunes | Mean invariant prunes |",
        "|---|---:|---:|---:|---:|",
    ]
    for regime, values in summary["regimes"].items():
        lines.append(
            f"| {regime} | {values['placement_hits']}/{values['instances']} | "
            f"{values['mean_complete_evaluation_reduction_pct']:.3f}% | "
            f"{values['mean_pruned_by_bound']:.1f} | "
            f"{values['mean_pruned_by_invariant']:.1f} |"
        )
    (output_dir / "R6_M2_AUDIT_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return summary


def main():
    require_registered_environment("r6_m2_certified_search_audit.py")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/r6_m2_r6a9")
    parser.add_argument("--seed-start", type=int, default=900)
    parser.add_argument("--n-seeds", type=int, default=10)
    args = parser.parse_args()
    summary = run(Path(args.output_dir), args.seed_start, args.n_seeds)
    print(json.dumps(summary, indent=2, sort_keys=True))
    raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()

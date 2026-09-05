from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from harmonic_coop.dynamic_offloading import InfeasibleBatchError
from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance
from r6_m2_certified_search_audit import exact_evaluate
from r6_m3_mechanism_campaign import (
    batch_row,
    build_bridge_stress,
    build_queue_stress,
    exhaustive_oracle,
    r5_engine,
    r6_engine,
)
from harmonic_coop.registered_environment import require_registered_environment

STANDARD_VARIANTS = {
    "HARMONIC-COOP": {},
    "Graph-response landscape": {
        "certified_bound_model": "graph",
        "certified_use_invariant_certificate": False,
    },
    "Separable harmonic bound": {
        "certified_use_calendar_bound": False,
    },
    "Tree best-first search": {
        "certified_use_calendar_landscape": False,
    },
    "No invariant certificate": {
        "certified_use_invariant_certificate": False,
    },
    "No queue LP": {
        "certified_use_queue_lp": False,
    },
    "Compute-calendar landscape": {
        "certified_bound_model": "zero",
        "certified_use_invariant_certificate": False,
    },
}

SCALING_VARIANTS = {
    "HARMONIC-COOP": {},
    "Graph-response landscape": {
        "certified_bound_model": "graph",
        "certified_use_invariant_certificate": False,
    },
    "Separable harmonic bound": {
        "certified_use_calendar_bound": False,
    },
}


def run_standard(out: Path, seeds: list[int]) -> pd.DataFrame:
    rows: list[dict] = []
    spec = AuditSpec()
    for regime in REGIMES:
        for seed in seeds:
            print(f"STANDARD regime={regime} seed={seed} oracle", flush=True)
            plant, tasks, kwargs, ls, ss = build_instance(spec, seed, regime)
            oracle = exhaustive_oracle(plant, tasks, kwargs, ls, ss)
            for variant, overrides in STANDARD_VARIANTS.items():
                print(f"  {variant}", flush=True)
                batch = r6_engine(plant, kwargs, ls, ss, overrides=overrides).decide_batch(tasks)
                _row = batch_row(
                    batch, family="standard", variant=variant,
                    regime=regime, seed=seed, oracle=oracle,
                    K=spec.K, n_servers=spec.n_servers,
                )


                _row["selection_complete_evaluations"] = _row["complete_evaluations"]
                _row["complete_evaluations_incl_scoring"] = _row["complete_evaluations"]
                _row["canonical_reevaluated"] = False
                rows.append(_row)
            try:
                batch = r5_engine(plant, kwargs, ls, ss).decide_batch(tasks)
                row = batch_row(
                    batch, family="standard", variant="R5 top-three",
                    regime=regime, seed=seed, oracle=oracle,
                    K=spec.K, n_servers=spec.n_servers,
                )








                row.update(_canonical_reevaluation(
                    plant, kwargs, ls, ss, tasks, batch, oracle))





                _sel = int(batch.screen_shortlist_size)
                _tot = int(oracle["total_placements"])
                row["complete_evaluations"] = _sel
                row["selection_complete_evaluations"] = _sel
                row["complete_evaluations_incl_scoring"] = _sel + 1
                row["evaluation_reduction_pct"] = 100.0 * (1.0 - _sel / _tot)
                row["evaluation_reduction_pct_incl_scoring"] = 100.0 * (
                    1.0 - (_sel + 1) / _tot
                )
                rows.append(row)
            except InfeasibleBatchError:
                pass
            try:
                batch = r6_engine(
                    plant, kwargs, ls, ss, solver_mode="particular"
                ).decide_batch(tasks)
                rows.append(_with_counts(batch_row(
                    batch, family="standard", variant="Particular-flow certified",
                    regime=regime, seed=seed, oracle=oracle,
                    K=spec.K, n_servers=spec.n_servers,
                )))
            except InfeasibleBatchError:
                rows.append({
                    "family": "standard", "variant": "Particular-flow certified",
                    "regime": regime, "seed": seed, "K": spec.K,
                    "n_servers": spec.n_servers, "infeasible": 1,
                })
    df = pd.DataFrame(rows)
    df.to_csv(out / "r6_m4_standard_rows.csv", index=False)
    return df


def run_scaling(out: Path, seeds: list[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for K in (3, 4, 5):
        spec = AuditSpec(K=K, n_servers=4)
        for seed in seeds:
            print(f"SCALING K={K} seed={seed} oracle", flush=True)
            plant, tasks, kwargs, ls, ss = build_instance(spec, seed, "tight")
            oracle = exhaustive_oracle(plant, tasks, kwargs, ls, ss)
            for variant, overrides in SCALING_VARIANTS.items():
                print(f"  {variant}", flush=True)
                batch = r6_engine(plant, kwargs, ls, ss, overrides=overrides).decide_batch(tasks)
                rows.append(batch_row(
                    batch, family="scaling", variant=variant,
                    regime="tight", seed=seed, oracle=oracle,
                    K=K, n_servers=spec.n_servers,
                ))
    df = pd.DataFrame(rows)
    df.to_csv(out / "r6_m4_scaling_rows.csv", index=False)
    return df


def run_anytime(out: Path, seeds: list[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for seed in seeds:
        spec = AuditSpec(K=4, n_servers=4)
        print(f"ANYTIME seed={seed} exact", flush=True)
        plant, tasks, kwargs, ls, ss = build_instance(
            spec, seed, "very_tight_loaded"
        )
        exact = r6_engine(plant, kwargs, ls, ss).decide_batch(tasks)
        for budget in (0.02, 0.05, 0.10, 0.15):
            batch = r6_engine(
                plant, kwargs, ls, ss, time_budget=budget
            ).decide_batch(tasks)
            rows.append({
                "seed": seed,
                "refinement_budget_s": budget,
                "total_decision_time_s": float(batch.decision_time_s),
                "objective": float(batch.objective),
                "exact_objective": float(exact.objective),
                "realised_relative_gap": (
                    float(batch.objective) - float(exact.objective)
                ) / max(abs(float(exact.objective)), 1e-12),
                "certified_relative_gap": float(batch.certified_relative_gap),
                "lower_bound": float(batch.certified_lower_bound),
                "upper_bound": float(batch.certified_upper_bound),
                "certificate_contains_optimum": int(
                    batch.certified_lower_bound <= exact.objective + 2e-6
                    and exact.objective <= batch.certified_upper_bound + 2e-6
                ),
                "complete_evaluations": int(batch.certified_complete_evaluations),
                "expanded_nodes": int(batch.certified_expanded_nodes),
                "timed_out": int(batch.certified_timed_out),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out / "r6_m4_anytime_rows.csv", index=False)
    return df


def run_certificate_stress(out: Path, seeds: list[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for seed in seeds:
        plant, tasks, kwargs, ls, ss, spec = build_queue_stress(seed)
        for name, enabled in (("Queue LP on", True), ("Queue LP off", False)):
            batch = r6_engine(
                plant, kwargs, ls, ss,
                overrides={"certified_use_queue_lp": enabled},
            ).decide_batch(tasks)
            rows.append(batch_row(
                batch, family="queue_stress", variant=name,
                regime="queue_hall", seed=seed, K=spec.K,
                n_servers=spec.n_servers,
            ))

        plant, tasks, kwargs, ls, ss, branch_edges = build_bridge_stress(seed)
        for name, enabled in (
            ("Invariant certificate on", True),
            ("Invariant certificate off", False),
        ):
            batch = r6_engine(
                plant, kwargs, ls, ss,
                overrides={
                    "certified_bound_model": "zero",
                    "certified_use_invariant_certificate": enabled,
                    "certified_use_queue_lp": False,
                    "certified_use_calendar_bound": False,
                    "certified_branching_rule": "fixed",
                    "certified_use_greedy_warm_start": False,
                    "certified_use_screen_warm_start": False,
                },
            ).decide_batch(tasks)
            row = batch_row(
                batch, family="invariant_stress", variant=name,
                regime="bridge_capacity", seed=seed, K=3, n_servers=4,
            )
            row["n_invariant_edges"] = len(branch_edges)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "r6_m4_certificate_stress_rows.csv", index=False)
    return df


def summarise(out: Path, standard: pd.DataFrame, scaling: pd.DataFrame,
              anytime: pd.DataFrame, stress: pd.DataFrame) -> dict:
    proposed = standard[standard.variant == "HARMONIC-COOP"]
    scale_prop = scaling[scaling.variant == "HARMONIC-COOP"]
    scale_graph = scaling[scaling.variant == "Graph-response landscape"]
    scale_sep = scaling[scaling.variant == "Separable harmonic bound"]

    def group_metrics(df: pd.DataFrame, keys: list[str]) -> list[dict]:
        result = []
        for labels, g in df.groupby(keys, dropna=False):
            labels = labels if isinstance(labels, tuple) else (labels,)
            row = {k: v for k, v in zip(keys, labels)}
            row.update({
                "instances": int(len(g)),
                "hit_rate": float(g.placement_hit.mean()) if "placement_hit" in g else None,
                "mean_eval_reduction_pct": float(g.evaluation_reduction_pct.mean()) if "evaluation_reduction_pct" in g else None,
                "mean_complete_evaluations": float(g.complete_evaluations.mean()),
                "median_decision_time_ms": float(1000.0 * g.decision_time_s.median()),
                "max_objective_gap_pct": float(100.0 * g.relative_objective_gap.abs().max()) if "relative_objective_gap" in g else None,
            })
            result.append(row)
        return result

    scale_by_k = {
        int(k): g for k, g in scale_prop.groupby("K")
    }
    graph_by_k = {
        int(k): g for k, g in scale_graph.groupby("K")
    }
    sep_by_k = {
        int(k): g for k, g in scale_sep.groupby("K")
    }
    k4_red = float(scale_by_k[4].evaluation_reduction_pct.mean())
    k5_red = float(scale_by_k[5].evaluation_reduction_pct.mean())
    graph_saving = 100.0 * (
        1.0 - scale_prop.complete_evaluations.sum()
        / max(float(scale_graph.complete_evaluations.sum()), 1.0)
    )
    calendar_saving = 100.0 * (
        1.0 - scale_prop.complete_evaluations.sum()
        / max(float(scale_sep.complete_evaluations.sum()), 1.0)
    )
    at100 = anytime[np.isclose(anytime.refinement_budget_s, 0.10)]

    queue = stress[stress.family == "queue_stress"].groupby("variant").agg(
        expanded=("expanded_nodes", "mean"),
        pruned=("pruned_by_queue", "mean"),
    )
    inv = stress[stress.family == "invariant_stress"].groupby("variant").agg(
        evaluations=("complete_evaluations", "mean"),
        pruned=("pruned_by_invariant", "mean"),
    )

    gates = {
        "exact_recovery_all_standard": bool(proposed.placement_hit.eq(1).all()),
        "exact_recovery_all_scaling": bool(scale_prop.placement_hit.eq(1).all()),
        "zero_capacity_violations": bool(max(proposed.capacity_violation.max(), scale_prop.capacity_violation.max()) <= 2e-6),
        "zero_equality_violations": bool(max(proposed.equality_violation.max(), scale_prop.equality_violation.max()) <= 2e-7),
        "K4_evaluation_reduction_ge_50pct": bool(k4_red >= 50.0),
        "K5_evaluation_reduction_ge_30pct": bool(k5_red >= 30.0),
        "fewer_exact_solves_than_graph_ge_20pct": bool(graph_saving >= 20.0),
        "calendar_response_saves_exact_solves_ge_20pct": bool(calendar_saving >= 20.0),
        "100ms_refinement_realised_gap_le_2pct": bool((100.0 * at100.realised_relative_gap.max()) <= 2.0 + 1e-9),
        "100ms_refinement_certified_gap_le_10pct": bool((100.0 * at100.certified_relative_gap.max()) <= 10.0 + 1e-9),
        "all_anytime_certificates_valid": bool(anytime.certificate_contains_optimum.eq(1).all()),
        "queue_certificate_active": bool(queue.loc["Queue LP on", "pruned"] > queue.loc["Queue LP off", "pruned"]),
        "invariant_certificate_active": bool(inv.loc["Invariant certificate on", "pruned"] > inv.loc["Invariant certificate off", "pruned"]),
    }

    report = {
        "stage": "R6-M4 certified harmonic-response landscape",
        "algorithm": {
            "name": "Certified Harmonic-Response Landscape Search",
            "core": [
                "dual-certified harmonic task-server responses",
                "persistent-calendar complete-placement lower bounds",
                "workflow-invariant edge certificates",
                "fractional queue completion certificates",
                "ordered exact refinement with global or anytime certificate",
            ],
        },
        "standard": group_metrics(standard, ["variant"]),
        "scaling": group_metrics(scaling, ["K", "variant"]),
        "headline": {
            "standard_optimum_recovery": f"{int(proposed.placement_hit.sum())}/{len(proposed)}",
            "scaling_optimum_recovery": f"{int(scale_prop.placement_hit.sum())}/{len(scale_prop)}",
            "K4_mean_evaluation_reduction_pct": k4_red,
            "K5_mean_evaluation_reduction_pct": k5_red,
            "exact_solve_saving_vs_graph_pct": graph_saving,
            "exact_solve_saving_from_calendar_response_pct": calendar_saving,
            "100ms_refinement_max_realised_gap_pct": float(100.0 * at100.realised_relative_gap.max()),
            "100ms_refinement_max_certified_gap_pct": float(100.0 * at100.certified_relative_gap.max()),
            "100ms_refinement_median_total_decision_time_ms": float(1000.0 * at100.total_decision_time_s.median()),
            "max_capacity_violation": float(max(proposed.capacity_violation.max(), scale_prop.capacity_violation.max())),
            "max_equality_violation": float(max(proposed.equality_violation.max(), scale_prop.equality_violation.max())),
        },
        "gates": gates,
        "passed": bool(all(gates.values())),
    }
    (out / "r6_m4_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    lines = [
        "# R6-M4 Certified Harmonic-Response Landscape",
        "",
        f"**Algorithm freeze decision:** {'READY' if report['passed'] else 'NOT READY'}",
        "",
        "## Algorithmic result",
        "",
        f"- Standard optimum recovery: {report['headline']['standard_optimum_recovery']}.",
        f"- Scaling optimum recovery: {report['headline']['scaling_optimum_recovery']}.",
        f"- K=4 evaluation reduction: {k4_red:.2f}%.",
        f"- K=5 evaluation reduction: {k5_red:.2f}%.",
        f"- Exact-solve saving versus graph-response search: {graph_saving:.2f}%.",
        f"- Exact-solve saving attributable to the calendar-response bound: {calendar_saving:.2f}%.",
        f"- At a 100 ms refinement budget: max realised gap {100*at100.realised_relative_gap.max():.2f}%, max certified gap {100*at100.certified_relative_gap.max():.2f}%.",
        f"- Median total decision time at that budget: {1000*at100.total_decision_time_s.median():.2f} ms.",
        "",
        "## Gate results",
        "",
    ]
    lines.extend(f"- {'PASS' if v else 'FAIL'}: {k}" for k, v in gates.items())
    (out / "R6_M4_ALGORITHM_FREEZE_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return report




def _with_counts(row):
    """Exact/restricted variants: scoring is part of the search."""
    row["selection_complete_evaluations"] = row["complete_evaluations"]
    row["complete_evaluations_incl_scoring"] = row["complete_evaluations"]
    row["canonical_reevaluated"] = False
    return row


def _canonical_reevaluation(plant, kwargs, link_state, server_state,
                            tasks, batch, oracle):
    """Re-score a heuristically selected placement under the canonical response.

    Returns the objective/feasibility/gap fields only; selection metadata such
    as shortlist size, decision time and certificate status is preserved by the
    caller.
    """
    engine = r6_engine(plant, kwargs, link_state, server_state)
    ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    decision_time = max(t.arrival for t in ordered)
    placement = tuple(int(x) for x in batch.placement)
    ev = exact_evaluate(engine, ordered, placement, decision_time)
    if not ev.feasible:
        return {"objective": float("inf"), "relative_objective_gap": float("inf"),
                "canonical_reevaluated": True}
    gap = (float(ev.objective) - oracle["objective"]) / max(abs(oracle["objective"]), 1e-12)
    return {
        "objective": float(ev.objective),
        "capacity_violation": float(getattr(ev, "capacity_violation", 0.0) or 0.0),
        "equality_violation": float(getattr(ev, "equality_violation", 0.0) or 0.0),
        "relative_objective_gap": gap,
        "canonical_reevaluated": True,
    }


def main() -> None:
    require_registered_environment("r6_m4_landscape_campaign.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="results/r6_m4")
    ap.add_argument("--standard-seeds", default="940,941,942")
    ap.add_argument("--scaling-seeds", default="1130,1131,1132")
    ap.add_argument("--anytime-seeds", default="1230,1231,1232")
    ap.add_argument("--stress-seeds", default="1030,1031,1032")
    args = ap.parse_args()
    parse = lambda x: [int(v) for v in x.split(",") if v.strip()]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    standard = run_standard(out, parse(args.standard_seeds))
    scaling = run_scaling(out, parse(args.scaling_seeds))
    anytime = run_anytime(out, parse(args.anytime_seeds))
    stress = run_certificate_stress(out, parse(args.stress_seeds))
    report = summarise(out, standard, scaling, anytime, stress)
    report["campaign_wall_time_s"] = perf_counter() - started
    (out / "r6_m4_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()

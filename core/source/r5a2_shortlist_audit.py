from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance, make_engine, safe_eval
from harmonic_coop.registered_environment import require_registered_environment

SHORTLISTS = (1, 2, 4, 8, 16)


def _miss_count(ev, tasks) -> int:
    deadlines = np.asarray([t.deadline for t in sorted(tasks, key=lambda x: (x.arrival, x.task_id))], float)
    return int(np.sum(np.asarray(ev.completion, float) > deadlines + 1e-12))


def main() -> None:
    require_registered_environment("r5a2_shortlist_audit.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="results/r5a2/shortlist_audit")
    ap.add_argument("--seed-start", type=int, default=903)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--shortlists", default=",".join(map(str, SHORTLISTS)))
    ap.add_argument("--regimes", default=",".join(REGIMES.keys()))
    args = ap.parse_args()
    shortlist_sizes = tuple(sorted({int(x) for x in args.shortlists.split(",") if x.strip()}))
    selected_regimes = tuple(x.strip() for x in args.regimes.split(",") if x.strip())
    unknown = set(selected_regimes) - set(REGIMES)
    if unknown:
        raise ValueError(f"unknown regimes: {sorted(unknown)}")
    if not shortlist_sizes or min(shortlist_sizes) <= 0:
        raise ValueError("shortlist sizes must be positive")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = AuditSpec()
    instance_rows: list[dict] = []
    placement_rows: list[dict] = []

    for regime in selected_regimes:
        for seed in range(args.seed_start, args.seed_start + args.n_seeds):
            t_instance = perf_counter()
            plant, tasks, kwargs, link_state, server_state = build_instance(spec, seed, regime)
            eng = make_engine(plant, kwargs, link_state, server_state, candidate_pool=None)
            placements: list[dict] = []
            false_rejects = 0
            harmonic_feasible = 0

            for placement in itertools.product(plant.servers, repeat=len(tasks)):
                placement = tuple(int(x) for x in placement)
                p = safe_eval(eng, tasks, placement, "particular")
                if p.feasible:
                    screen = p
                else:
                    screen = safe_eval(eng, tasks, placement, "feasibility_projection")
                h = safe_eval(eng, tasks, placement, "harmonic")
                if h.feasible:
                    harmonic_feasible += 1
                    if not p.feasible:
                        false_rejects += 1
                record = {
                    "regime": regime,
                    "seed": seed,
                    "placement": ";".join(map(str, placement)),
                    "particular_feasible": int(p.feasible),
                    "screen_feasible": int(screen.feasible),
                    "harmonic_feasible": int(h.feasible),
                    "screen_objective": float(screen.objective),
                    "harmonic_objective": float(h.objective),
                    "harmonic_miss_count": _miss_count(h, tasks) if h.feasible else -1,
                    "screen_capacity_violation": float(screen.routing.capacity_violation),
                    "harmonic_capacity_violation": float(h.routing.capacity_violation),
                    "harmonic_equality_violation": float(h.routing.equality_violation),
                }
                placements.append(record)
                placement_rows.append(record)

            feasible = [r for r in placements if r["harmonic_feasible"]]
            if not feasible:
                raise RuntimeError(f"no harmonic-feasible placement for {regime}/{seed}")
            feasible.sort(key=lambda r: (r["harmonic_objective"], r["placement"]))
            exact = feasible[0]
            screened = [r for r in placements if r["screen_feasible"] and r["harmonic_feasible"]]
            screened.sort(key=lambda r: (r["screen_objective"], r["placement"]))
            if not screened:
                raise RuntimeError(f"no feasibility-corrected screen placement for {regime}/{seed}")
            exact_rank = next((i + 1 for i, r in enumerate(screened) if r["placement"] == exact["placement"]), None)
            if exact_rank is None:
                raise AssertionError("exact feasible optimum absent from feasibility-corrected screen")

            for L in shortlist_sizes:
                top = screened[: min(L, len(screened))]
                selected = min(top, key=lambda r: (r["harmonic_objective"], r["placement"]))
                denom = max(abs(float(exact["harmonic_objective"])), 1e-12)
                gap = (float(selected["harmonic_objective"]) - float(exact["harmonic_objective"])) / denom
                instance_rows.append({
                    "scale": spec.name,
                    "regime": regime,
                    "seed": seed,
                    "shortlist_size": L,
                    "total_placements": len(placements),
                    "harmonic_feasible_placements": harmonic_feasible,
                    "particular_false_rejections": false_rejects,
                    "particular_false_rejection_rate_harmonic_feasible": false_rejects / max(harmonic_feasible, 1),
                    "exact_placement": exact["placement"],
                    "exact_objective": exact["harmonic_objective"],
                    "exact_miss_count": exact["harmonic_miss_count"],
                    "exact_screen_rank": exact_rank,
                    "exact_in_top_L": int(exact_rank <= L),
                    "selected_placement": selected["placement"],
                    "selected_objective": selected["harmonic_objective"],
                    "selected_miss_count": selected["harmonic_miss_count"],
                    "global_hit": int(selected["placement"] == exact["placement"]),
                    "relative_gap": float(gap),
                    "additional_miss": int(selected["harmonic_miss_count"] > exact["harmonic_miss_count"]),
                    "selected_capacity_violation": selected["harmonic_capacity_violation"],
                    "selected_equality_violation": selected["harmonic_equality_violation"],
                    "instance_runtime_s": perf_counter() - t_instance,
                })
            print(regime, seed, "false", false_rejects, "exact_rank", exact_rank, flush=True)

    with (out / "r5a2_shortlist_instances.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(instance_rows[0]))
        w.writeheader(); w.writerows(instance_rows)
    with (out / "r5a2_placement_landscape.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(placement_rows[0]))
        w.writeheader(); w.writerows(placement_rows)

    aggregate: dict[str, dict] = {}
    passing: list[int] = []
    for L in shortlist_sizes:
        rr = [r for r in instance_rows if r["shortlist_size"] == L]
        per_regime = {}
        for regime in selected_regimes:
            rg = [r for r in rr if r["regime"] == regime]
            per_regime[regime] = {
                "n": len(rg),
                "global_hit_rate": float(np.mean([r["global_hit"] for r in rg])),
                "top_L_inclusion_rate": float(np.mean([r["exact_in_top_L"] for r in rg])),
                "mean_relative_gap": float(np.mean([r["relative_gap"] for r in rg])),
                "worst_relative_gap": float(np.max([r["relative_gap"] for r in rg])),
                "additional_miss_cases": int(sum(r["additional_miss"] for r in rg)),
            }
        gates = {
            "overall_global_hit_ge_98pct": float(np.mean([r["global_hit"] for r in rr])) >= 0.98,
            "each_regime_global_hit_ge_95pct": all(v["global_hit_rate"] >= 0.95 for v in per_regime.values()),
            "worst_gap_le_0_5pct": float(np.max([r["relative_gap"] for r in rr])) <= 0.005,
            "no_additional_miss": sum(r["additional_miss"] for r in rr) == 0,
            "all_selected_certified": all(
                r["selected_capacity_violation"] <= 2e-6 and r["selected_equality_violation"] <= 2e-7
                for r in rr
            ),
        }
        aggregate[str(L)] = {
            "n_instances": len(rr),
            "overall_global_hit_rate": float(np.mean([r["global_hit"] for r in rr])),
            "overall_top_L_inclusion_rate": float(np.mean([r["exact_in_top_L"] for r in rr])),
            "mean_relative_gap": float(np.mean([r["relative_gap"] for r in rr])),
            "p95_relative_gap": float(np.quantile([r["relative_gap"] for r in rr], 0.95)),
            "worst_relative_gap": float(np.max([r["relative_gap"] for r in rr])),
            "additional_miss_cases": int(sum(r["additional_miss"] for r in rr)),
            "per_regime": per_regime,
            "gates": gates,
            "passed": all(gates.values()),
        }
        if all(gates.values()):
            passing.append(L)

    false_summary = {}
    base_rows = [r for r in instance_rows if r["shortlist_size"] == shortlist_sizes[0]]
    for regime in selected_regimes:
        rg = [r for r in base_rows if r["regime"] == regime]
        false_summary[regime] = {
            "false_rejections": int(sum(r["particular_false_rejections"] for r in rg)),
            "harmonic_feasible_placements": int(sum(r["harmonic_feasible_placements"] for r in rg)),
            "false_rejection_rate_harmonic_feasible": float(
                sum(r["particular_false_rejections"] for r in rg) /
                max(sum(r["harmonic_feasible_placements"] for r in rg), 1)
            ),
            "instances_with_false_rejection": int(sum(r["particular_false_rejections"] > 0 for r in rg)),
        }

    report = {
        "audit": "R5-A2 exact shortlist-size audit",
        "seed_start": args.seed_start,
        "n_seeds_per_regime": args.n_seeds,
        "shortlist_sizes": shortlist_sizes,
        "regimes": selected_regimes,
        "false_rejection_summary": false_summary,
        "aggregate": aggregate,
        "smallest_passing_shortlist": min(passing) if passing else None,
        "any_shortlist_passed": bool(passing),
    }
    (out / "r5a2_shortlist_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

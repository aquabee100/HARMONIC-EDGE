from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from r8_common import (OUTPUT_DIR, AuditSpec, batch_row, build_instance, canonical_objective, placement_in_task_order,
                       exhaustive_search, force_full_routing, instrument_routing,
                       r6_engine)
from r6_m3_mechanism_campaign import r5_engine

GENERIC = {
    "certified_bound_model": "zero",
    "certified_use_capacity_lp": False,
    "certified_use_calendar_bound": False,
    "certified_use_calendar_landscape": False,
    "certified_use_assignment_lp_bound": False,
    "certified_use_invariant_certificate": False,
    "certified_use_queue_lp": False,
}
SCREEN_OFF = {"certified_bound_model": "graph", "certified_use_capacity_lp": False}


def run(K: int, seeds, regimes, budget: float, out):
    rows = []
    for regime in regimes:
        for seed in seeds:
            spec = AuditSpec(K=K, n_servers=4)
            plant, tasks, kw, ls, ss = build_instance(spec, seed, regime)
            ex_eng = instrument_routing(r6_engine(plant, kw, ls, ss))
            t_ex = time.perf_counter()
            oracle = exhaustive_search(ex_eng, tasks)
            t_ex = time.perf_counter() - t_ex
            if not np.isfinite(oracle["objective"]):
                print(K, regime, seed, "SKIP: no feasible placement exists", flush=True)
                rows.append({"variant": "instance infeasible", "regime": regime, "seed": seed, "K": K})
                continue

            def certified(overrides=None, full=False):
                eng = r6_engine(plant, kw, ls, ss, overrides=overrides or {}, time_budget=budget)
                if full:
                    force_full_routing(eng)
                instrument_routing(eng)
                t0 = time.perf_counter()
                b = eng.decide_batch(tasks)
                r = batch_row(b, family="r8_ablation", variant="", regime=regime, seed=seed, K=K, n_servers=4)
                r["wall_time_s"] = time.perf_counter() - t0
                r["routing_time_s"] = eng._r8_routing_s
                r["routing_calls"] = eng._r8_routing_calls
                pl = placement_in_task_order(b, tasks)
                r["reported_objective"] = r["objective"]
                r["objective"] = canonical_objective(plant, kw, ls, ss, tasks, pl)
                r["placement"] = ";".join(map(str, pl))
                return r

            variants = {
                "Full HARMONIC-EDGE": lambda: certified(),
                "- harmonic routing (full edge-space)": lambda: certified(full=True),
                "- topology-aware screening (graph-cycle bounds)": lambda: certified(SCREEN_OFF),
                "- all three (generic B&B, full routing)": lambda: certified(GENERIC, full=True),
            }
            for name, fn in variants.items():
                r = fn()
                r["variant"] = name
                rows.append(r)

            ex = oracle
            rows.append({"variant": "- certified search (exhaustive enumeration)", "regime": regime, "seed": seed,
                         "K": K, "objective": ex["objective"], "complete_evaluations": ex["evaluations"],
                         "decision_time_s": t_ex, "wall_time_s": t_ex,
                         "routing_time_s": ex_eng._r8_routing_s, "routing_calls": ex_eng._r8_routing_calls,
                         "certified_optimal": 1, "certified_gap": 0.0,
                         "placement": ";".join(map(str, ex["placement"]))})
            eng = instrument_routing(r5_engine(plant, kw, ls, ss))
            t0 = time.perf_counter()
            b = eng.decide_batch(tasks)
            r = batch_row(b, family="r8_ablation", variant="Fast mode (no certified search)", regime=regime,
                          seed=seed, K=K, n_servers=4)
            r["wall_time_s"] = time.perf_counter() - t0
            r["routing_time_s"] = eng._r8_routing_s
            r["routing_calls"] = eng._r8_routing_calls
            r["certified_optimal"] = 0
            r["reported_objective"] = r["objective"]
            r["objective"] = canonical_objective(plant, kw, ls, ss, tasks, placement_in_task_order(b, tasks))
            r["placement"] = ";".join(map(str, placement_in_task_order(b, tasks)))
            rows.append(r)

            for r in rows[-6:]:
                if r.get("variant") == "instance infeasible":
                    continue
                r["oracle_objective"] = oracle["objective"]
                r["rel_gap_to_optimum_pct"] = 100 * (r["objective"] - oracle["objective"]) / abs(oracle["objective"])
                r["total_placements"] = 4 ** K
                print(K, regime, seed, f"{r['variant']:<50s}", f"evals={r['complete_evaluations']:>5}",
                      f"t={r['wall_time_s']:.3f}s route={r['routing_time_s']:.3f}s",
                      f"gap={r['rel_gap_to_optimum_pct']:.4f}% closed={r['certified_optimal']}", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="+", default=[4, 5])
    ap.add_argument("--budget", type=float, default=60.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[8110, 8111, 8112])
    args = ap.parse_args()
    rows = []
    for K in args.K:
        rows += run(K, tuple(args.seeds), ("tight", "very_tight_loaded"), args.budget,
                    OUTPUT_DIR / f"r8_component_ablation_K{K}.csv")
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "r8_component_ablation_rows.csv", index=False)
    s = df.groupby(["K", "variant"], sort=False).agg(
        n=("seed", "size"), closed=("certified_optimal", "sum"),
        median_evals=("complete_evaluations", "median"), median_time_s=("wall_time_s", "median"),
        median_routing_s=("routing_time_s", "median"), median_routing_calls=("routing_calls", "median"),
        mean_gap_pct=("rel_gap_to_optimum_pct", "mean"), max_gap_pct=("rel_gap_to_optimum_pct", "max"),
    ).reset_index()
    s.to_csv(OUTPUT_DIR / "r8_component_ablation_summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()

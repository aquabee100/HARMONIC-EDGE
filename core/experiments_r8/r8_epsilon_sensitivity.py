from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from r8_common import OUTPUT_DIR, AuditSpec, build_instance, r6_engine
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import (CommodityDemand, MultiCommodityCost,
                                          solve_multicommodity_harmonic)
from r4a4_strong_baselines_scaling import SCALING_SPECS, build_problem

EPS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
SPECS = ("G30", "G60_K2", "G60", "G60_K4", "G60_K6", "G100")
SCALES = (1e-2, 1.0, 1e2)


def exact_objective(cost: MultiCommodityCost, X: np.ndarray) -> float:
    c0 = MultiCommodityCost(q=cost.q, d=cost.d, smooth_eps=1e-300, commodity_ridge=cost.commodity_ridge,
                            commodity_linear=cost.commodity_linear)
    return c0.value(X)


def scaled_problem(spec_name: str, seed: int, s: float):
    spec = next(x for x in SCALING_SPECS if x.name == spec_name)
    cx, comms, cost, cap, X_p = build_problem(spec, seed)
    comms = [CommodityDemand(b=s * np.asarray(c.b), c=None if c.c is None else s * np.asarray(c.c), name=c.name)
             for c in comms]
    base = dict(q=cost.q / s, d=cost.d, commodity_ridge=cost.commodity_ridge, commodity_linear=cost.commodity_linear)
    return spec, cx, comms, base, s * cap, s * X_p


def part1(seeds):
    rows = []
    for spec_name, seed, s in itertools.product(SPECS, seeds, SCALES):
        spec, cx, comms, base, cap, X_p = scaled_problem(spec_name, seed, s)
        H = harmonic_basis(cx)
        ref_cost = MultiCommodityCost(smooth_eps=1e-9 * s, **base)
        ref = solve_multicommodity_harmonic(cx, comms, ref_cost, cap, harmonic=H, X_p=X_p, max_iter=2000, tol=1e-10)
        ref_obj = exact_objective(ref_cost, ref.X)
        for policy, eps0 in itertools.product(("absolute", "normalized"), EPS):
            eps = eps0 if policy == "absolute" else eps0 * s
            cost = MultiCommodityCost(smooth_eps=eps, **base)
            sol = solve_multicommodity_harmonic(cx, comms, cost, cap, harmonic=H, X_p=X_p, max_iter=2000, tol=1e-8)
            absX = np.abs(sol.X)
            over = np.sum(np.sqrt(sol.X ** 2 + eps ** 2) - absX, axis=0)
            exact_load = absX.sum(axis=0)
            rows.append({
                "spec": spec_name, "seed": seed, "K": spec.K, "n_edges": cx.n_edges, "beta_1": H.beta_1,
                "traffic_scale": s, "policy": policy, "eps_setting": eps0, "eps_effective": eps,
                "success": int(sol.success), "iterations": sol.iterations, "solve_s": sol.solve_time_s,
                "exact_obj_rel_dev": abs(exact_objective(cost, sol.X) - ref_obj) / abs(ref_obj),
                "max_capacity_conservatism": float(np.max(over / cap)),
                "bound_K_eps_over_C": float(spec.K * eps / np.min(cap)),
                "max_exact_utilization": float(np.max(exact_load / cap)),
                "exact_capacity_violation": float(np.max(np.maximum(exact_load - cap, 0.0))),
            })
        print(spec_name, seed, s, flush=True)
    return pd.DataFrame(rows)


def part2(seeds, Ks):
    rows = []
    for K, regime, seed in itertools.product(Ks, ("tight", "very_tight_loaded"), seeds):
        plant, tasks, kw, ls, ss = build_instance(AuditSpec(K=K, n_servers=4), seed, regime)
        for eps in EPS:
            eng = r6_engine(plant, kw, ls, ss, overrides={"smooth_eps": eps})
            b = eng.decide_batch(tasks)
            rows.append({"K": K, "regime": regime, "seed": seed, "eps": eps,
                         "placement": ";".join(map(str, b.placement)), "objective": float(b.objective),
                         "closed": int(b.certified_optimal), "evals": int(b.certified_complete_evaluations),
                         "decision_time_s": float(b.decision_time_s),
                         "capacity_violation": float(b.capacity_violation)})
            print(K, regime, seed, eps, rows[-1]["placement"], rows[-1]["objective"], flush=True)
    df = pd.DataFrame(rows)
    ref = df[df.eps == 1e-5].set_index(["K", "regime", "seed"])
    df["same_placement_as_1e-5"] = [int(r.placement == ref.loc[(r.K, r.regime, r.seed), "placement"]) for r in df.itertuples()]
    df["obj_rel_change_vs_1e-5"] = [abs(r.objective - ref.loc[(r.K, r.regime, r.seed), "objective"]) /
                                    abs(ref.loc[(r.K, r.regime, r.seed), "objective"]) for r in df.itertuples()]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["1", "2", "both"], default="both")
    ap.add_argument("--routing-seeds", type=int, nargs="+", default=[600, 601, 602])
    ap.add_argument("--decision-seeds", type=int, nargs="+", default=[8110, 8111, 8112])
    args = ap.parse_args()
    if args.part in ("1", "both"):
        d1 = part1(tuple(args.routing_seeds))
        d1.to_csv(OUTPUT_DIR / "r8_eps_routing_rows.csv", index=False)
        s1 = d1.groupby(["policy", "traffic_scale", "eps_setting"]).agg(
            n=("success", "size"), success=("success", "mean"), med_iter=("iterations", "median"),
            max_obj_dev=("exact_obj_rel_dev", "max"), med_obj_dev=("exact_obj_rel_dev", "median"),
            max_conservatism=("max_capacity_conservatism", "max"), max_bound=("bound_K_eps_over_C", "max"),
            max_viol=("exact_capacity_violation", "max")).reset_index()
        s1.to_csv(OUTPUT_DIR / "r8_eps_routing_summary.csv", index=False)
        sK = d1[(d1.policy == "absolute") & (d1.traffic_scale == 1.0)].groupby(["K", "eps_setting"]).agg(
            max_obj_dev=("exact_obj_rel_dev", "max"), max_conservatism=("max_capacity_conservatism", "max"),
            med_iter=("iterations", "median")).reset_index()
        sK.to_csv(OUTPUT_DIR / "r8_eps_routing_byK.csv", index=False)
        print(s1.to_string(index=False)); print(sK.to_string(index=False))
    if args.part in ("2", "both"):
        d2 = part2(tuple(args.decision_seeds), (3, 4))
        d2.to_csv(OUTPUT_DIR / "r8_eps_decision_rows.csv", index=False)
        s2 = d2.groupby(["K", "eps"]).agg(n=("seed", "size"), same_placement=("same_placement_as_1e-5", "sum"),
                                          max_obj_change=("obj_rel_change_vs_1e-5", "max"), closed=("closed", "sum"),
                                          med_evals=("evals", "median"), med_time=("decision_time_s", "median"),
                                          max_cap_viol=("capacity_violation", "max")).reset_index()
        s2.to_csv(OUTPUT_DIR / "r8_eps_decision_summary.csv", index=False)
        print(s2.to_string(index=False))


if __name__ == "__main__":
    main()

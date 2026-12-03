from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd

from r8_common import OUTPUT_DIR, AuditSpec, build_instance, exact_evaluate, r6_engine
from r8_topologies import build_complex, build_instance_from_topology
from r8_topology_generalization import family_members
from r8_routing_baselines import conic_solve
from harmonic_coop.dynamic_offloading import InfeasibleBatchError
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import equality_violation

TOL = 1e-9


def capture_routing(eng, log):
    orig = eng._solve_routing

    def wrapped(commodities, cost, *a, **k):
        sol = orig(commodities, cost, *a, **k)
        log.append((list(commodities), cost, np.asarray(eng._batch_capacity(), float).copy(), sol))
        return sol
    eng._solve_routing = wrapped
    return eng


def audit(plant, kw, ls, ss, tasks, meta, check_routing=True, max_routing_checks=600):
    row = dict(meta)
    tasks = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    dt = max(t.arrival for t in tasks)
    eng = r6_engine(plant, kw, ls, ss)
    log = []
    capture_routing(eng, log)
    cache = eng._build_certified_pair_cache(tasks, dt)
    J, routing_logs = {}, []
    t0 = time.perf_counter()
    for pl in itertools.product(*cache.candidate_lists):
        pl = tuple(int(x) for x in pl)
        n0 = len(log)
        ev = exact_evaluate(eng, tasks, pl, dt)
        J[pl] = float(ev.objective) if ev.feasible else np.inf
        routing_logs.extend(log[n0:])
        if len(log) == n0 and not np.isfinite(J[pl]):
            row["rejected_by_server_queue"] = row.get("rejected_by_server_queue", 0) + 1
        cap_ok = eng._certified_absolute_capacity_feasible(pl, cache)
        if not cap_ok and np.isfinite(J[pl]):
            row["capacity_lp_false_prunes"] = row.get("capacity_lp_false_prunes", 0) + 1
    row["landscape_s"] = time.perf_counter() - t0
    row["placements"] = len(J)
    row["feasible_placements"] = int(sum(np.isfinite(v) for v in J.values()))
    J_star = min(J.values())
    row["J_star"] = J_star
    row.setdefault("capacity_lp_false_prunes", 0)
    row.setdefault("rejected_by_server_queue", 0)
    n_part = n_viol = n_false_prune = 0
    worst = 0.0
    for fixed in itertools.product(*[[-1] + list(map(int, lst)) for lst in cache.candidate_lists]):
        fixed = tuple(fixed)
        comp = [v for pl, v in J.items() if all(f < 0 or f == p for f, p in zip(fixed, pl))]
        best = min(comp) if comp else np.inf
        n_part += 1
        state = eng._certified_admissible_servers(fixed, cache)
        pruned = state is None
        if not pruned:
            residual, allowed = state
            if all(f >= 0 for f in fixed):
                pruned = False
            else:
                pruned = (not eng._certified_queue_completion_feasible(fixed, cache, residual, allowed)
                          or not eng._certified_invariant_completion_feasible(fixed, cache, allowed))
            if not pruned and any(f < 0 for f in fixed):
                lb = eng._certified_node_bound(fixed, cache, allowed)
                if np.isfinite(best) and lb > best + TOL * (1 + abs(best)):
                    n_viol += 1
                    worst = max(worst, (lb - best) / max(1.0, abs(best)))
        if pruned and np.isfinite(best):
            n_false_prune += 1
    row.update(partial_placements=n_part, lb_violations=n_viol, max_lb_violation_rel=worst,
               false_infeasibility_prunes=n_false_prune)
    eng2 = r6_engine(plant, kw, ls, ss)
    try:
        b = eng2.decide_batch(list(tasks))
        order = {d.task_id: d.server for d in b.decisions}
        pl = tuple(int(order[t.task_id]) for t in tasks)
        Jc = J.get(pl, np.nan)
        lower = float(b.certified_lower_bound); upper = float(b.certified_upper_bound)
        row.update(certified_claim="optimal" if b.certified_optimal else "not closed",
                   certified_objective=Jc,
                   certified_matches_optimum=int(np.isfinite(J_star) and abs(Jc - J_star) <= 1e-6 * max(1, abs(J_star))),
                   interval_contains=int((np.isnan(lower) or lower <= J_star * (1 + 1e-9) + 1e-12)
                                         and (np.isnan(upper) or J_star <= upper * (1 + 1e-9) + 1e-12)),
                   certified_lower=lower, certified_upper=upper)
    except InfeasibleBatchError as exc:
        row.update(certified_claim="infeasible", certified_reason=str(exc)[:80],
                   infeasibility_confirmed=int(not np.isfinite(J_star)))
    if check_routing:
        cx = plant.cx
        n_chk = n_dis_feas = n_eng_only_infeasible = n_unres = 0
        max_obj = max_eq = max_capv = 0.0
        step = max(1, len(routing_logs) // max_routing_checks)
        for comms, cost, cap, sol in routing_logs[::step]:
            X, info = conic_solve(cx, comms, cost, cap, "full")
            n_chk += 1
            if info["status"] not in ("optimal", "optimal_inaccurate", "infeasible", "infeasible_inaccurate"):
                n_unres += 1
                continue
            ref_ok = X is not None
            if bool(sol.success) != ref_ok:
                n_dis_feas += 1
                if ref_ok and not sol.success:
                    n_eng_only_infeasible += 1
            if sol.success:
                max_eq = max(max_eq, float(equality_violation(cx, comms, sol.X)))
                max_capv = max(max_capv, float(np.max(np.maximum(cost.load(sol.X) - cap, 0.0))))
            if sol.success and ref_ok:
                ref = cost.value(X)
                max_obj = max(max_obj, abs(sol.objective - ref) / max(1.0, abs(ref)))
        row.update(routing_checked=n_chk, routing_reference_unresolved=n_unres, routing_feasibility_disagreements=n_dis_feas,
                   routing_engine_infeasible_ref_feasible=n_eng_only_infeasible,
                   max_routing_obj_rel_diff=max_obj, max_eq_residual=max_eq, max_capacity_violation=max_capv)
    return row


def grid_cases(K_list, seeds, regimes, k5_seeds):
    for K in K_list:
        for regime in regimes:
            for seed in (seeds if K < 5 else k5_seeds):
                plant, tasks, kw, ls, ss = build_instance(AuditSpec(K=K, n_servers=4), seed, regime)
                yield dict(source="grid exact-search", family="S16 grid", seed=seed, regime=regime, K=K), \
                    (plant, kw, ls, ss, tasks)


def topo_cases(families, members, regimes, K, infeasible_list):
    for fam in families:
        for i, (seed, topo) in enumerate(family_members(fam, range(1, 7))):
            if i >= members:
                break
            cx = build_complex(topo); Hs = harmonic_basis(cx)
            for regime in regimes:
                plant, tasks, kw, ls, ss = build_instance_from_topology(topo, seed, regime, K, cx=cx, Hs=Hs)
                yield dict(source="non-grid", family=fam, seed=seed, regime=regime, K=K), (plant, kw, ls, ss, tasks)
    for fam, seed, regime in infeasible_list:
        for s, topo in family_members(fam, range(1, 7)):
            if int(s) == int(seed):
                cx = build_complex(topo); Hs = harmonic_basis(cx)
                plant, tasks, kw, ls, ss = build_instance_from_topology(topo, s, regime, K, cx=cx, Hs=Hs)
                yield dict(source="reported infeasible", family=fam, seed=s, regime=regime, K=K), \
                    (plant, kw, ls, ss, tasks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="r8_certificate_audit_rows.csv")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = [8110, 8111, 8112, 8113, 8114, 8115]
    regimes = ("tight", "very_tight_loaded")
    infeasible = pd.read_csv(OUTPUT_DIR / "r8_topology_rows_merged.csv")
    infeasible = infeasible[infeasible.variant == "instance infeasible"][["topology", "seed", "regime"]]
    inf_list = [tuple(r) for r in infeasible.itertuples(index=False)]
    if a.quick:
        cases = itertools.chain(grid_cases([3], seeds[:1], regimes[:1], []),
                                topo_cases(["GENIND-S"], 1, regimes[:1], 4, inf_list[:1]))
    else:
        cases = itertools.chain(grid_cases([3, 4, 5], seeds, regimes, [8110, 8111]),
                                topo_cases(["GENIND-S", "Ring-of-rings", "Mesh-40", "GeNESIS-SWaT", "GeNESIS-EPIC"],
                                           3, regimes, 4, inf_list))
    path = OUTPUT_DIR / a.out
    rows, done = [], set()
    if path.exists() and not a.quick:
        prev = pd.read_csv(path); rows = prev.to_dict("records")
        done = {(r["source"], r["family"], int(r["seed"]), r["regime"], int(r["K"])) for r in rows}
    for meta, (plant, kw, ls, ss, tasks) in cases:
        key = (meta["source"], meta["family"], int(meta["seed"]), meta["regime"], int(meta["K"]))
        if key in done:
            continue
        t0 = time.perf_counter()
        r = audit(plant, kw, ls, ss, tasks, meta)
        r["audit_s"] = time.perf_counter() - t0
        rows.append(r)
        pd.DataFrame(rows).to_csv(path, index=False)
        print({k: r.get(k) for k in ("source", "family", "seed", "regime", "K", "placements", "feasible_placements",
                                    "lb_violations", "false_infeasibility_prunes", "capacity_lp_false_prunes",
                                    "certified_claim", "certified_matches_optimum", "infeasibility_confirmed",
                                    "routing_feasibility_disagreements", "max_routing_obj_rel_diff", "audit_s")},
              flush=True)


if __name__ == "__main__":
    main()

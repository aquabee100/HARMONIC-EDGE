from __future__ import annotations

import argparse
import dataclasses
import itertools
import time

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import beta as beta_dist

from r8_common import OUTPUT_DIR, AuditSpec, build_instance, exact_evaluate, r6_engine
from r8_topologies import GENESIS_PLANTS, build_instance_from_topology, genesis, genind
from harmonic_coop.dynamic_offloading import InfeasibleBatchError


def instances(grid_seeds, genind_seeds, use_genesis, K=3):
    for seed in grid_seeds:
        plant, tasks, kw, ls, ss = build_instance(AuditSpec(K=K, n_servers=4), seed, "tight")
        yield "Grid S16", seed, plant, tasks, kw, ls, ss
    for seed in genind_seeds:
        plant, tasks, kw, ls, ss = build_instance_from_topology(genind(seed), seed, "tight", K)
        yield "GENIND-S", seed, plant, tasks, kw, ls, ss
    if use_genesis:
        for name in GENESIS_PLANTS:
            seed = int(name.split("_")[1].split("-")[0])
            plant, tasks, kw, ls, ss = build_instance_from_topology(genesis(name), seed, "tight", K)
            yield "GeNESIS-" + name.split("_")[0], seed, plant, tasks, kw, ls, ss


def regenerate_deadlines(plant, tasks):
    servers = list(plant.servers)
    median_speed = float(np.median(np.asarray(plant.server_speed)[servers]))
    median_link = float(np.median(plant.link_capacity))
    out = []
    for t in tasks:
        expected_compute = float(np.sum(t.stage_load)) / max(median_speed, 1e-9)
        expected_network = 3.0 * float(t.data_size[0]) / max(median_link, 1e-9)
        out.append(dataclasses.replace(t, deadline=float(t.arrival + 0.84 * (expected_compute + expected_network + 0.2))))
    return out


def calibrate(plant, tasks, kw, ls, ss, target=0.95):
    W = kw["routing_window"]
    for _ in range(6):
        tasks = regenerate_deadlines(plant, tasks)
        b0 = r6_engine(plant, kw, ls, ss).decide_batch(tasks)
        X0 = np.vstack([d.commodity_flow for d in b0.decisions])
        u = float(np.max(np.abs(X0).sum(axis=0) / (np.asarray(plant.link_capacity) * W)))
        if abs(u - target) < 0.01:
            break
        plant = dataclasses.replace(plant, link_capacity=np.asarray(plant.link_capacity) * u / target)
    return plant, tasks, u


def recourse_feasible(Xp_sel, H, cap):
    K, m = Xp_sel.shape
    LP_COUNTER["checks"] += 1
    if np.all(np.abs(Xp_sel).sum(0) <= cap + 1e-12):
        return True
    LP_COUNTER["lp"] += 1
    beta = H.shape[1] if H.size else 0
    if beta == 0:
        return bool(np.all(np.abs(Xp_sel).sum(0) <= cap + 1e-12))
    na, nz = K * beta, K * m
    A, b = [], []
    import scipy.sparse as sp
    rows, cols, vals = [], [], []
    r = 0
    for k in range(K):
        for e in range(m):
            for sgn in (1.0, -1.0):
                for j in range(beta):
                    if H[e, j] != 0.0:
                        rows.append(r); cols.append(k * beta + j); vals.append(sgn * H[e, j])
                rows.append(r); cols.append(na + k * m + e); vals.append(-1.0)
                b.append(-sgn * Xp_sel[k, e]); r += 1
    for e in range(m):
        for k in range(K):
            rows.append(r); cols.append(na + k * m + e); vals.append(1.0)
        b.append(cap[e]); r += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, na + nz))
    res = linprog(np.zeros(na + nz), A_ub=A, b_ub=np.asarray(b),
                  bounds=[(None, None)] * na + [(0, None)] * nz, method="highs")
    return res.status == 0


def cp_upper(failures, n, conf_alpha):
    if failures >= n:
        return 1.0
    return float(beta_dist.ppf(1 - conf_alpha, failures + 1, n - failures))


LP_COUNTER = {"checks": 0, "lp": 0}


def robust_decide(plant, tasks, kw, ls, ss, rho, n_design, eps, conf_beta, rng, early_stop=False, sampler=None):
    t0 = time.perf_counter()
    eng = r6_engine(plant, kw, ls, ss)
    ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    t_dec = max(t.arrival for t in ordered)
    cache = eng._build_certified_pair_cache(ordered, t_dec)
    H = np.asarray(eng._harmonic.H, float)
    W = kw["routing_window"]
    margin = len(ordered) * float(eng.smooth_eps)
    cap_nom = np.asarray(plant.link_capacity) * W - len(ordered) * float(eng.smooth_eps)
    placements = [tuple(int(x) for x in p) for p in itertools.product(*cache.candidate_lists)]
    placements = [pl for pl in placements
                  if recourse_feasible(np.stack([cache.Xp[k, s] for k, s in enumerate(pl)]), H, cap_nom)]
    P = max(len(placements), 1)
    deltas = (rng.uniform(0, rho, size=(n_design, plant.cx.n_edges)) if sampler is None
              else sampler(rng, rho, n_design))
    caps = np.asarray(plant.link_capacity)[None, :] * (1 - deltas) * W - margin
    f_max = -1
    while f_max + 1 < n_design and cp_upper(f_max + 1, n_design, conf_beta / P) <= eps:
        f_max += 1
    stats = []
    n_checks = 0
    for pl in placements:
        Xp_sel = np.stack([cache.Xp[k, s] for k, s in enumerate(pl)])
        fails = 0
        for s in range(n_design):
            n_checks += 1
            if not recourse_feasible(Xp_sel, H, caps[s]):
                fails += 1
                if early_stop and fails > f_max:
                    break
        ub = cp_upper(fails, n_design, conf_beta / P)
        stats.append((pl, fails, ub))
    admissible = [s for s in stats if s[2] <= eps]
    best, best_obj = None, np.inf
    pool = admissible if admissible else stats
    for pl, _, _ in pool:
        ev = exact_evaluate(eng, ordered, pl, t_dec)
        if ev.feasible and ev.objective < best_obj - 1e-12:
            best, best_obj = (pl, ev), float(ev.objective)
    info = {"P": P, "P_all": int(np.prod([len(c) for c in cache.candidate_lists])),
            "admissible": len(admissible), "fallback": int(not admissible),
            "design_time_s": time.perf_counter() - t0, "scenario_checks": n_checks, "f_max": f_max}
    if best is None:
        return None, info
    pl, ev = best
    info.update(placement=pl, objective=best_obj,
                design_fail_ub=[s[2] for s in stats if s[0] == pl][0])
    return (pl, ev), info


def committed(plant, kw, ls, ss, tasks, policy, rho):
    derates = (0.0,) if policy == "nominal" else (rho / 2, rho / 4, rho / 8, 0.0)
    for der in derates:
        p_dec = dataclasses.replace(plant, link_capacity=np.asarray(plant.link_capacity) * (1 - der))
        try:
            b = r6_engine(p_dec, kw, ls, ss).decide_batch(tasks)
        except InfeasibleBatchError:
            continue
        order = {d.task_id: d for d in b.decisions}
        tid = [t.task_id for t in sorted(tasks, key=lambda t: (t.arrival, t.task_id))]
        pl = tuple(order[t].server for t in tid)
        X = np.vstack([order[t].commodity_flow for t in tid])
        eng = r6_engine(plant, kw, ls, ss)
        o = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
        ev = exact_evaluate(eng, o, pl, max(t.arrival for t in o))
        return pl, X, float(ev.objective), der
    return None


def split_and_defer(eng, chunk, t_elapsed=0.0):
    t0 = time.perf_counter()
    try:
        b = eng.decide_batch(chunk)
        delay = t_elapsed + (time.perf_counter() - t0)
        return int(sum(d.completion + delay <= d.deadline + 1e-12 for d in b.decisions)), 0, delay
    except InfeasibleBatchError:
        delay = t_elapsed + (time.perf_counter() - t0)
        if len(chunk) <= 1:
            return 0, len(chunk), delay
        cut = (len(chunk) + 1) // 2
        m1, d1, delay = split_and_defer(eng, chunk[:cut], delay)
        m2, d2, delay = split_and_defer(eng, chunk[cut:], delay)
        return m1 + m2, d1 + d2, delay


def evaluate(plant, kw, ls, ss, tasks, pl, X, rho, draws, rng, sampler=None, redecide=True):
    W = kw["routing_window"]
    o = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    t_dec = max(t.arrival for t in o)
    load = np.abs(X).sum(axis=0)
    out = []
    for d in range(draws):
        delta = rng.uniform(0, rho, size=plant.cx.n_edges) if sampler is None else sampler(rng, rho, 1)[0]
        cap_r = np.asarray(plant.link_capacity) * (1 - delta)
        ls_r = np.asarray(ls) + rng.uniform(0, 0.3 * rho, size=plant.cx.n_edges)
        p_real = dataclasses.replace(plant, link_capacity=cap_r)
        overload = int(np.max(load / (cap_r * W)) > 1 + 1e-9)
        eng = r6_engine(p_real, kw, ls_r, ss)
        t0 = time.perf_counter()
        ev = exact_evaluate(eng, o, pl, t_dec)
        rec_ms = 1e3 * (time.perf_counter() - t0)
        if ev.feasible:
            met = int(sum(ev.completion[k] <= o[k].deadline + 1e-12 for k in range(len(o))))
            deferred = 0
        elif redecide:
            met, deferred, _ = split_and_defer(r6_engine(p_real, kw, ls_r, ss), list(o))
        else:
            met, deferred = 0, 0
        out.append({"draw": d, "overload": overload, "recourse_feasible": int(ev.feasible), "recourse_ms": rec_ms,
                    "deadlines_met": met, "deferred": deferred, "K": len(o)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-seeds", type=int, nargs="+", default=[8110, 8111, 8112, 8113, 8114, 8115])
    ap.add_argument("--genind-seeds", type=int, nargs="*", default=[1, 2, 3])
    ap.add_argument("--genesis", action="store_true")
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--eps", type=float, default=0.10)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--design", type=int, default=400)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--out", default="r8_robust_rows.csv")
    args = ap.parse_args()
    rows = []
    done_designs = set()
    for name, seed, plant, tasks, kw, ls, ss in instances(args.grid_seeds, args.genind_seeds, args.genesis):
        if name.startswith("GeNESIS") and name in done_designs:
            continue
        try:
            plant, tasks, util = calibrate(plant, tasks, kw, ls, ss)
        except InfeasibleBatchError as exc:
            print(name, seed, "SKIP: intact batch certified infeasible:", exc, flush=True)
            rows.append({"instance": name, "seed": seed, "policy": "instance infeasible"})
            continue
        done_designs.add(name)
        for rho in args.rhos:
            plans = {}
            for pol in ("nominal", "headroom"):
                c = committed(plant, kw, ls, ss, tasks, pol, rho)
                if c:
                    plans[pol] = c + ({},)
            rob, info = robust_decide(plant, tasks, kw, ls, ss, rho, args.design, args.eps, args.beta,
                                      np.random.default_rng([seed, int(1000 * rho), 1]))
            if rob is not None:
                pl, ev = rob
                plans["robust"] = (pl, np.asarray(ev.routing.X), float(ev.objective), np.nan, info)
            for pol, (pl, X, obj, der, inf) in plans.items():
                ev_rows = evaluate(plant, kw, ls, ss, tasks, pl, X, rho, args.draws,
                                   np.random.default_rng([seed, int(1000 * rho), 2]))
                for r in ev_rows:
                    r.update(instance=name, seed=seed, rho=rho, policy=pol, nominal_objective=obj, derate=der,
                         calibrated_util=util, P_all=inf.get("P_all", np.nan),
                             admissible=inf.get("admissible", np.nan), P=inf.get("P", np.nan),
                             fallback=inf.get("fallback", np.nan), design_time_s=inf.get("design_time_s", np.nan),
                             design_fail_ub=inf.get("design_fail_ub", np.nan))
                rows += ev_rows
                g = pd.DataFrame(ev_rows)
                print(name, seed, rho, f"{pol:9s}", f"obj={obj:.3f}", f"P(ovl)={g.overload.mean():.2f}",
                      f"P(no recourse)={1 - g.recourse_feasible.mean():.2f}",
                      f"deadlines={g.deadlines_met.sum()}/{g.K.sum()}", inf if pol == "robust" else "", flush=True)
            pd.DataFrame(rows).to_csv(OUTPUT_DIR / args.out, index=False)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / args.out, index=False)


if __name__ == "__main__":
    main()

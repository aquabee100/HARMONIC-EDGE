from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter

import cvxpy as cp
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

from r8_common import OUTPUT_DIR
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import (MultiCommodityCost, commodity_from_source_sink,
                                          equality_violation, particular_flows,
                                          solve_multicommodity_full_reference, solve_multicommodity_harmonic)
from r4a4_strong_baselines_scaling import SCALING_SPECS, PeakRSSSampler, build_problem
from r8_topologies import build_complex
from harmonic_coop.feasible_flow import ParticularFlowOperator
from r8_topology_generalization import family_members


def build_problem_on(cx, K, seed):
    rng = np.random.default_rng(45_000 + seed + 17 * cx.n_nodes + 31 * K)
    comms = []
    for k in range(K):
        src = int(rng.integers(0, cx.n_nodes))
        snk = int(rng.integers(0, cx.n_nodes - 1)); snk += snk >= src
        vol = float(rng.uniform(0.4, 1.0))
        face = int(k % min(4, cx.n_faces)) if cx.n_faces else None
        comms.append(commodity_from_source_sink(cx, source=src, sink=snk, volume=vol, workflow_face=face,
                                                workflow_magnitude=0.12 * vol, name=f"commodity-{k}"))
    X_p = particular_flows(cx, comms)
    cap = np.maximum(2.50 * np.sum(np.abs(X_p), axis=0), 0.50)
    cost = MultiCommodityCost(q=1.0 / np.maximum(cap, 0.1), d=rng.uniform(0.01, 0.10, size=cx.n_edges),
                              smooth_eps=1e-5, commodity_ridge=1e-8,
                              commodity_linear=rng.uniform(0.0, 0.03, size=(K, cx.n_edges)))
    return cx, comms, cost, cap, X_p


def cycle_basis_matrix(cx):
    G = nx.Graph(); G.add_nodes_from(range(cx.n_nodes))
    idx = {}
    for k, (i, j) in enumerate(cx.edges):
        G.add_edge(i, j); idx[(i, j)] = (k, 1.0); idx[(j, i)] = (k, -1.0)
    rows, cols, vals, c = [], [], [], 0
    for cyc in nx.cycle_basis(G):
        for a, b in zip(cyc, cyc[1:] + cyc[:1]):
            k, sgn = idx[(a, b)]
            rows.append(k); cols.append(c); vals.append(sgn)
        c += 1
    return sp.csc_matrix((vals, (rows, cols)), shape=(cx.n_edges, c))


def conic_solve(cx, comms, cost, cap, mode, X_p=None, H=None, C=None, retry=False):
    K, m = len(comms), cx.n_edges
    t0 = perf_counter()
    B1 = sp.csr_matrix(np.asarray(cx.B1, float))
    B2T = sp.csr_matrix(np.asarray(cx.B2, float).T) if cx.n_faces else None
    bmat = np.array([np.asarray(c.b, float) for c in comms]).T
    cmat = (np.array([np.zeros(cx.n_faces) if c.c is None else np.asarray(c.c, float) for c in comms]).T
            if cx.n_faces else None)
    cons = []
    if mode == "full":
        XT = cp.Variable((m, K))
        cons += [B1 @ XT == bmat]
        if B2T is not None:
            cons += [B2T @ XT == cmat]
    elif mode == "cycle":
        Y = cp.Variable((C.shape[1], K))
        XT = X_p.T + C @ Y
        if B2T is not None:
            cons += [B2T @ XT == cmat]
    else:
        A = cp.Variable((H.shape[1], K))
        XT = X_p.T + H @ A
    S = cp.Variable((m, K))
    xf = cp.reshape(XT, (m * K,), order="F")
    sf = cp.reshape(S, (m * K,), order="F")
    cons += [cp.SOC(sf, cp.vstack([xf, np.full(m * K, cost.smooth_eps)]), axis=0)]
    load = cp.sum(S, axis=1)
    cons += [load <= cap]
    W = cost.commodity_linear.T if cost.commodity_linear is not None else np.zeros((m, K))
    obj = (0.5 * cp.sum(cp.multiply(cost.q, cp.square(load))) + cost.d @ load + cp.sum(cp.multiply(W, S))
           + 0.5 * cost.commodity_ridge * cp.sum_squares(xf))
    prob = cp.Problem(cp.Minimize(obj), cons)
    attempts = [dict(solver=cp.CLARABEL)]
    if retry:
        attempts += [dict(solver=cp.CLARABEL, max_iter=1000, static_regularization_constant=1e-7,
                          tol_feas=1e-7, tol_gap_abs=1e-7, tol_gap_rel=1e-7),
                     dict(solver=cp.SCS, eps_abs=1e-9, eps_rel=1e-9, max_iters=200000)]
    used = None
    for kw_s in attempts:
        try:
            prob.solve(**kw_s)
            if prob.status in ("optimal", "optimal_inaccurate", "infeasible", "infeasible_inaccurate"):
                used = kw_s["solver"] + ("" if kw_s is attempts[0] else "-retry")
                break
        except cp.error.SolverError:
            continue
    if used is None:
        return None, {"status": "solver_error", "total_s": perf_counter() - t0, "solve_s": np.nan,
                      "iters": np.nan, "n_var": int(sum(v.size for v in prob.variables())), "solver": None}
    total = perf_counter() - t0
    st = prob.solver_stats
    X = np.asarray(XT.value).T if prob.status in ("optimal", "optimal_inaccurate") else None
    return X, {"status": prob.status, "total_s": total, "solve_s": float(st.solve_time or np.nan),
               "iters": st.num_iters if st.num_iters is not None else np.nan,
               "n_var": int(sum(v.size for v in prob.variables())), "solver": used}


def measure(cx, comms, cost, cap, X_p_given, slsqp_full, repeats):
    K, m = len(comms), cx.n_edges
    out = {}
    tb = []
    for _ in range(repeats):
        t0 = perf_counter(); Hs = harmonic_basis(cx); tb.append(perf_counter() - t0)
    tc = []
    for _ in range(repeats):
        t0 = perf_counter(); C = cycle_basis_matrix(cx); tc.append(perf_counter() - t0)
    tp, to = [], []
    for _ in range(repeats):
        t0 = perf_counter(); op = ParticularFlowOperator.from_complex(cx); to.append(perf_counter() - t0)
    bs = np.array([np.asarray(c.b, float) for c in comms])
    cs = (np.array([np.zeros(cx.n_faces) if c.c is None else np.asarray(c.c, float) for c in comms])
          if cx.n_faces else None)
    for _ in range(max(repeats, 20)):
        t0 = perf_counter(); X_p = op.solve_many(bs, cs); tp.append(perf_counter() - t0)
    assert np.allclose(X_p, X_p_given, atol=1e-8)
    out["particular_op_s"] = median(to)
    H = Hs.H
    out["basis_s"], out["cycle_basis_s"], out["particular_s"] = median(tb), median(tc), median(tp)
    out["beta_1"], out["cycle_rank"] = Hs.beta_1, C.shape[1]

    def rec(name, X, solve_s, total_s, iters, n_var, rss):
        if X is None:
            out.update({f"{name}_ok": 0}); return
        load = cost.load(X)
        out.update({f"{name}_ok": 1, f"{name}_obj": cost.value(X), f"{name}_solve_s": solve_s,
                    f"{name}_total_s": total_s, f"{name}_iters": iters, f"{name}_nvar": n_var,
                    f"{name}_eq_res": equality_violation(cx, comms, X),
                    f"{name}_cap_res": float(np.max(np.maximum(load - cap, 0.0))), f"{name}_rss_mb": rss})

    ts, it = [], []
    with PeakRSSSampler() as mem:
        for _ in range(repeats):
            s = solve_multicommodity_harmonic(cx, comms, cost, cap, harmonic=Hs, X_p=X_p, max_iter=900, tol=1e-6)
            ts.append(s.solve_time_s); it.append(s.iterations)
        t0 = perf_counter(); X = X_p + s.alpha @ H.T; trec = perf_counter() - t0
    rec("harm_slsqp", s.X if s.success else None, median(ts), median(ts) + trec, median(it), K * Hs.beta_1,
        mem.delta_bytes / 2**20)
    for name, mode in (("harm_clarabel", "harmonic"), ("cycle_clarabel", "cycle"), ("full_clarabel", "full")):
        res = []
        with PeakRSSSampler() as mem:
            for _ in range(repeats):
                res.append(conic_solve(cx, comms, cost, cap, mode, X_p=X_p, H=H, C=C))
        X, _ = res[-1]
        rec(name, X, median(r[1]["solve_s"] for r in res), median(r[1]["total_s"] for r in res),
            median(r[1]["iters"] for r in res), res[-1][1]["n_var"], mem.delta_bytes / 2**20)
    if slsqp_full:
        with PeakRSSSampler() as mem:
            f = solve_multicommodity_full_reference(cx, comms, cost, cap, X0=X_p, max_iter=1200, tol=1e-6)
        rec("full_slsqp", f.X if f.success else None, f.solve_time_s, f.solve_time_s, f.iterations, K * m,
            mem.delta_bytes / 2**20)
    pre_h = out["basis_s"] + out["particular_op_s"] + out["particular_s"]
    pre_c = out["cycle_basis_s"] + out["particular_op_s"] + out["particular_s"]
    if out.get("harm_slsqp_ok"):
        out["harm_slsqp_cold_s"] = pre_h + out["harm_slsqp_total_s"]
        out["harm_slsqp_warm_s"] = out["particular_s"] + out["harm_slsqp_total_s"]
    if out.get("harm_clarabel_ok"):
        out["harm_clarabel_cold_s"] = pre_h + out["harm_clarabel_total_s"]
        out["harm_clarabel_warm_s"] = out["particular_s"] + out["harm_clarabel_solve_s"]
    if out.get("cycle_clarabel_ok"):
        out["cycle_clarabel_cold_s"] = pre_c + out["cycle_clarabel_total_s"]
        out["cycle_clarabel_warm_s"] = out["particular_s"] + out["cycle_clarabel_solve_s"]
    if out.get("full_clarabel_ok"):
        out["full_clarabel_cold_s"] = out["full_clarabel_total_s"]
        out["full_clarabel_warm_s"] = out["full_clarabel_solve_s"]
    if out.get("full_slsqp_ok"):
        out["full_slsqp_cold_s"] = out["full_slsqp_warm_s"] = out["full_slsqp_total_s"]
    objs = [out[k] for k in out if k.endswith("_obj")]
    best = min(objs)
    for k in [k for k in out if k.endswith("_obj")]:
        out[k.replace("_obj", "_obj_gap")] = (out[k] - best) / abs(best)
    return out


def instances(grid_scales, grid_seeds, topo_families, topo_seeds, K_topo):
    for name in grid_scales:
        spec = next(s for s in SCALING_SPECS if s.name == name)
        for seed in grid_seeds:
            cx, comms, cost, cap, X_p = build_problem(spec, seed)
            yield name, seed, cx, comms, cost, cap, X_p
    for fam in topo_families:
        for seed, topo in family_members(fam, topo_seeds):
            cx = build_complex(topo)
            yield fam, seed, *build_problem_on(cx, K_topo, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs="+", default=["G30", "G60", "G60_K6", "G100", "G144", "G225"])
    ap.add_argument("--grid-seeds", type=int, nargs="+", default=[600, 601, 602, 603, 604])
    ap.add_argument("--topo", nargs="*", default=["Mesh-70", "GENIND-L", "GeNESIS-SWaT-mixed", "GeNESIS-EPIC-wide"])
    ap.add_argument("--topo-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--K-topo", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--slsqp-full-max-edges", type=int, default=1000)
    ap.add_argument("--out", default="r8_routing_baselines_rows.csv")
    a = ap.parse_args()
    rows = []
    path = OUTPUT_DIR / a.out
    done = set()
    if path.exists():
        prev = pd.read_csv(path); rows = prev.to_dict("records"); done = {(r["instance"], r["seed"]) for r in rows}
    for name, seed, cx, comms, cost, cap, X_p in instances(a.grid, a.grid_seeds, a.topo, a.topo_seeds, a.K_topo):
        if (name, seed) in done:
            continue
        r = {"instance": name, "seed": seed, "n_nodes": cx.n_nodes, "n_edges": cx.n_edges,
             "n_faces": cx.n_faces, "K": len(comms)}
        r.update(measure(cx, comms, cost, cap, X_p, cx.n_edges <= a.slsqp_full_max_edges,
                         1 if cx.n_edges > 300 else a.repeats))
        rows.append(r)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(name, seed, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()
                           if k.endswith(("_total_s", "_obj_gap", "_iters"))}, flush=True)


if __name__ == "__main__":
    main()

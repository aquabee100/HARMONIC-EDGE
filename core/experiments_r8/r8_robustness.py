from __future__ import annotations

import argparse
import dataclasses
import itertools
import time

import networkx as nx
import numpy as np
import pandas as pd

from r8_common import OUTPUT_DIR, AuditSpec, build_instance, exact_evaluate, r6_engine
from r8_topologies import GENESIS_STOCK as GENESIS_PLANTS, build_instance_from_topology, genesis, genind

GRID_SEEDS = (8110, 8111, 8112)
GENIND_SEEDS = (1, 2, 3)
USE_GENESIS = False
from harmonic_coop.cell_complex import CellComplex
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.scenario import Plant
from harmonic_coop.dynamic_offloading import InfeasibleBatchError


def instances(K=3):
    for seed in GRID_SEEDS:
        plant, tasks, kw, ls, ss = build_instance(AuditSpec(K=K, n_servers=4), seed, "tight")
        yield "Grid S16", seed, plant, tasks, kw, ls, ss
    for seed in GENIND_SEEDS:
        topo = genind(seed)
        plant, tasks, kw, ls, ss = build_instance_from_topology(topo, seed, "tight", K)
        yield "GENIND-S", seed, plant, tasks, kw, ls, ss
    if USE_GENESIS:
        for name in GENESIS_PLANTS:
            seed = int(name.split("_")[1].split("-")[0])
            plant, tasks, kw, ls, ss = build_instance_from_topology(genesis(name), seed, "tight", K)
            yield "GeNESIS-" + name.split("_")[0], seed, plant, tasks, kw, ls, ss


def degrade(plant, tasks, kw, ls, ss, failed_edges=(), failed_node=None):
    cx = plant.cx
    failed = set(failed_edges)
    if failed_node is not None:
        failed |= {k for k, (i, j) in enumerate(cx.edges) if failed_node in (i, j)}
    keep = [k for k in range(cx.n_edges) if k not in failed]
    edges = [cx.edges[k] for k in keep]
    edge_set = {frozenset(e) for e in edges}

    def face_ok(f):
        return all(frozenset((f[a], f[(a + 1) % len(f)])) in edge_set for a in range(len(f)))

    old_faces = list(cx.faces)
    kept_faces = [f for f in old_faces if face_ok(f)]
    remap = {i: kept_faces.index(f) for i, f in enumerate(old_faces) if face_ok(f)}
    t0 = time.perf_counter()
    cx2 = CellComplex(cx.n_nodes, edges, kept_faces)
    cx2.check_chain_complex()
    H2 = harmonic_basis(cx2)
    basis_s = time.perf_counter() - t0
    servers = [s for s in plant.servers if s != failed_node]
    gateways = [g for g in plant.gateways if g != failed_node]
    plant2 = Plant(cx2, plant.server_speed, plant.server_capacity, np.asarray(plant.link_capacity)[keep],
                   kept_faces + [w for w in plant.workflows[len(old_faces):]], gateways, servers)
    n_f = len(kept_faces)
    tasks2 = []
    for t in tasks:
        wid = remap.get(t.workflow_id, n_f + 10_000) if t.workflow_id < len(old_faces) else n_f + 10_000
        tasks2.append(dataclasses.replace(t, workflow_id=wid))
    kw2 = dict(kw); kw2["precomputed_harmonic"] = H2
    return plant2, tasks2, kw2, np.asarray(ls)[keep], ss, basis_s, keep, len(old_faces) - n_f


def connected(n_nodes, edges, must):
    G = nx.Graph(); G.add_nodes_from(must); G.add_edges_from(edges)
    return all(nx.has_path(G, must[0], v) for v in must[1:])


def reroute(plant, tasks, kw, ls, ss, placement):
    eng = r6_engine(plant, kw, ls, ss)
    ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    t0 = time.perf_counter()
    ev = exact_evaluate(eng, ordered, tuple(placement), max(t.arrival for t in ordered))
    return ev, time.perf_counter() - t0


def part_a(rng_seed=7):
    rows = []
    rng = np.random.default_rng(rng_seed)
    for name, seed, plant, tasks, kw, ls, ss in instances():
        eng = r6_engine(plant, kw, ls, ss)
        try:
            base = eng.decide_batch(tasks)
        except InfeasibleBatchError as exc:
            print(name, seed, "SKIP: intact batch certified infeasible:", exc, flush=True)
            rows.append(dict(instance=name, seed=seed, scenario="instance infeasible", skipped=1))
            continue
        order = {d.task_id: d for d in base.decisions}
        tid_sorted = [t.task_id for t in sorted(tasks, key=lambda t: (t.arrival, t.task_id))]
        placement = tuple(order[t].server for t in tid_sorted)
        X = np.vstack([order[t].commodity_flow for t in tid_sorted])
        cx = plant.cx
        G = nx.Graph(); G.add_edges_from(cx.edges)
        bridges = {frozenset(e) for e in nx.bridges(G)}
        nonbridge = [k for k, e in enumerate(cx.edges) if frozenset(e) not in bridges]
        used = [k for k in nonbridge if np.max(np.abs(X[:, k])) > 1e-7]
        scen = [("1 link", (k,), None) for k in rng.choice(used, size=min(8, len(used)), replace=False)]
        pairs = list(itertools.combinations(used, 2)); rng.shuffle(pairs)
        n2 = 0
        for a, b in pairs:
            if n2 >= 5:
                break
            e2 = [e for k, e in enumerate(cx.edges) if k not in (a, b)]
            if connected(cx.n_nodes, e2, [t.origin for t in tasks] + list(plant.servers)):
                scen.append(("2 links", (int(a), int(b)), None)); n2 += 1
        for s in plant.servers:
            if s in placement:
                scen.append(("server node", (), int(s)))
        for kind, fe, fn in scen:
            plant2, tasks2, kw2, ls2, ss2, basis_s, keep, n_dereg = degrade(plant, tasks, kw, ls, ss, fe, fn)
            failed = [k for k in range(cx.n_edges) if k not in set(keep)]
            disrupted = int(sum(np.max(np.abs(X[i, failed])) > 1e-7 for i in range(len(tasks)))) if failed else 0
            if fn is not None:
                hit = {i for i in range(len(tasks)) if failed and np.max(np.abs(X[i, failed])) > 1e-7}
                hit |= {i for i, p in enumerate(placement) if p == fn}
                disrupted = len(hit)
            row = dict(instance=name, seed=seed, scenario=kind, failed_links=len(failed), failed_node=fn,
                       deregistered_relations=n_dereg, relation_dropped=int(n_dereg > 0), beta_1_before=eng.beta_1,
                       beta_1_after=kw2["precomputed_harmonic"].beta_1, disrupted_tasks=disrupted,
                       K=len(tasks), basis_rebuild_ms=1e3 * basis_s, nominal_objective=float(base.objective),
                       nominal_decision_s=float(base.decision_time_s))
            if fn is None or fn not in placement:
                ev, rt = reroute(plant2, tasks2, kw2, ls2, ss2, placement)
                row.update(reroute_feasible=int(ev.feasible), reroute_objective=float(ev.objective),
                           reroute_ms=1e3 * rt)
            else:
                row.update(reroute_feasible=0, reroute_objective=np.inf, reroute_ms=np.nan)
            t0 = time.perf_counter()
            try:
                b2 = r6_engine(plant2, kw2, ls2, ss2).decide_batch(tasks2)
                row.update(redecide_feasible=int(np.isfinite(b2.objective)), redecide_objective=float(b2.objective),
                           redecide_closed=int(b2.certified_optimal), redecide_s=time.perf_counter() - t0)
            except InfeasibleBatchError as exc:
                row.update(redecide_feasible=0, redecide_objective=np.inf, redecide_closed=0,
                           redecide_s=time.perf_counter() - t0, error=str(exc)[:80])
            if row["reroute_feasible"] and row["redecide_feasible"]:
                row["reroute_gap_pct"] = 100 * (row["reroute_objective"] - row["redecide_objective"]) / abs(row["redecide_objective"])
            row["redecide_degradation_pct"] = 100 * (row["redecide_objective"] - row["nominal_objective"]) / abs(row["nominal_objective"])
            rows.append(row)
            print(name, seed, kind, fe, fn, f"disrupt={disrupted}/{len(tasks)}",
                  f"dereg={n_dereg} b1 {row['beta_1_before']}->{row['beta_1_after']}",
                  f"basis={row['basis_rebuild_ms']:.2f}ms reroute={row.get('reroute_feasible')} ({row.get('reroute_ms', 0):.1f}ms)",
                  f"gap={row.get('reroute_gap_pct', float('nan')):.3f}% redecide={row['redecide_s']:.2f}s", flush=True)
    return pd.DataFrame(rows)


def part_b(n_draws=100, n_oracle=10, rhos=(0.1, 0.2, 0.3), rng_seed=11):
    rows = []
    for name, seed, plant, tasks, kw, ls, ss in instances():
        W = kw["routing_window"]
        try:
            r6_engine(plant, kw, ls, ss).decide_batch(tasks)
        except InfeasibleBatchError as exc:
            print(name, seed, "SKIP: intact batch certified infeasible:", exc, flush=True)
            continue
        for _ in range(4):
            b0 = r6_engine(plant, kw, ls, ss).decide_batch(tasks)
            X0 = np.vstack([d.commodity_flow for d in b0.decisions])
            u = float(np.max(np.abs(X0).sum(axis=0) / (np.asarray(plant.link_capacity) * W)))
            if abs(u - 0.95) < 0.01:
                break
            plant = dataclasses.replace(plant, link_capacity=np.asarray(plant.link_capacity) * u / 0.95)
        print(name, seed, "calibrated nominal bottleneck utilisation", round(u, 3), flush=True)
        for rho in rhos:
            for policy in ("nominal", "headroom"):
                derates = (0.0,) if policy == "nominal" else (rho / 2, rho / 4, rho / 8, 0.0)
                b = None
                for der in derates:
                    p_dec = dataclasses.replace(plant, link_capacity=np.asarray(plant.link_capacity) * (1 - der))
                    try:
                        b = r6_engine(p_dec, kw, ls, ss).decide_batch(tasks)
                        break
                    except InfeasibleBatchError:
                        continue
                if b is None:
                    continue
                order = {d.task_id: d for d in b.decisions}
                tid = [t.task_id for t in sorted(tasks, key=lambda t: (t.arrival, t.task_id))]
                placement = tuple(order[t].server for t in tid)
                X = np.vstack([order[t].commodity_flow for t in tid])
                load = np.abs(X).sum(axis=0)
                rng = np.random.default_rng(rng_seed + seed)
                for d in range(n_draws):
                    delta = rng.uniform(0, rho, size=plant.cx.n_edges)
                    cap_r = np.asarray(plant.link_capacity) * (1 - delta)
                    ls_r = np.asarray(ls) + rng.uniform(0, 0.3 * rho, size=plant.cx.n_edges)
                    over = load / (cap_r * W)
                    p_real = dataclasses.replace(plant, link_capacity=cap_r)
                    ev, rt = reroute(p_real, tasks, kw, ls_r, ss, placement)
                    row = dict(instance=name, seed=seed, rho=rho, policy=policy, draw=d, derate=der,
                               decided_objective=float(b.objective), overload=int(np.max(over) > 1 + 1e-9),
                               max_utilisation=float(np.max(over)), recourse_feasible=int(ev.feasible),
                               recourse_objective=float(ev.objective), recourse_ms=1e3 * rt)
                    if d < n_oracle:
                        try:
                            o = r6_engine(p_real, kw, ls_r, ss).decide_batch(tasks)
                            row["oracle_objective"] = float(o.objective)
                            if ev.feasible:
                                row["recourse_gap_pct"] = 100 * (ev.objective - o.objective) / abs(o.objective)
                        except InfeasibleBatchError:
                            row["oracle_objective"] = np.inf
                    rows.append(row)
                sub = pd.DataFrame([r for r in rows if r["instance"] == name and r["seed"] == seed
                                    and r["rho"] == rho and r["policy"] == policy])
                print(name, seed, rho, policy, f"P(overload)={sub.overload.mean():.3f}",
                      f"recourse feas={sub.recourse_feasible.mean():.3f} t={sub.recourse_ms.median():.1f}ms",
                      f"gap={sub.get('recourse_gap_pct', pd.Series([np.nan])).mean():.4f}%", flush=True)
    return pd.DataFrame(rows)


def main():
    global GRID_SEEDS, GENIND_SEEDS, USE_GENESIS
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B", "both"], default="both")
    ap.add_argument("--grid-seeds", type=int, nargs="+", default=list(GRID_SEEDS))
    ap.add_argument("--genind-seeds", type=int, nargs="+", default=list(GENIND_SEEDS))
    ap.add_argument("--genesis", action="store_true")
    ap.add_argument("--draws", type=int, default=100)
    args = ap.parse_args()
    GRID_SEEDS, GENIND_SEEDS, USE_GENESIS = tuple(args.grid_seeds), tuple(args.genind_seeds), args.genesis
    if args.part in ("A", "both"):
        a = part_a(); a.to_csv(OUTPUT_DIR / "r8_failures_rows.csv", index=False)
        s = a.groupby(["instance", "scenario"]).agg(
            n=("seed", "size"), disrupted=("disrupted_tasks", "sum"), tasks=("K", "sum"),
            dereg=("deregistered_relations", "sum"), basis_ms_med=("basis_rebuild_ms", "median"),
            reroute_feasible=("reroute_feasible", "sum"), reroute_ms_med=("reroute_ms", "median"),
            reroute_gap_mean=("reroute_gap_pct", "mean"), reroute_gap_max=("reroute_gap_pct", "max"),
            redecide_feasible=("redecide_feasible", "sum"), redecide_closed=("redecide_closed", "sum"),
            redecide_s_med=("redecide_s", "median"), degradation_mean=("redecide_degradation_pct", "mean")).reset_index()
        s.to_csv(OUTPUT_DIR / "r8_failures_summary.csv", index=False); print(s.to_string(index=False))
    if args.part in ("B", "both"):
        b = part_b(n_draws=args.draws); b.to_csv(OUTPUT_DIR / "r8_congestion_rows.csv", index=False)
        s = b.groupby(["rho", "policy"]).agg(
            n=("draw", "size"), p_overload=("overload", "mean"), max_util_p95=("max_utilisation", lambda x: x.quantile(.95)),
            recourse_feasible=("recourse_feasible", "mean"), recourse_ms_med=("recourse_ms", "median"),
            recourse_gap_mean=("recourse_gap_pct", "mean"), recourse_gap_max=("recourse_gap_pct", "max"),
            decided_obj_mean=("decided_objective", "mean")).reset_index()
        s.to_csv(OUTPUT_DIR / "r8_congestion_summary.csv", index=False); print(s.to_string(index=False))


if __name__ == "__main__":
    main()

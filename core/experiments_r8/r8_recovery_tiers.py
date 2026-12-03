from __future__ import annotations

import argparse
import itertools
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.linalg import null_space

from r8_common import OUTPUT_DIR, exact_evaluate, r6_engine
import r8_robustness as rb
from harmonic_coop.cell_complex import CellComplex
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import CommodityDemand
from harmonic_coop.scenario import Plant
from harmonic_coop.dynamic_offloading import InfeasibleBatchError

TIERS = ("implied", "connectivity")
RES_TOL = 1e-6


def tier_model(plant, tasks, kw, ls, ss, failed_edges, failed_node, tier):
    cx = plant.cx
    failed = set(failed_edges)
    if failed_node is not None:
        failed |= {k for k, (i, j) in enumerate(cx.edges) if failed_node in (i, j)}
    keep = [k for k in range(cx.n_edges) if k not in failed]
    F = sorted(failed)
    B2 = np.asarray(cx.B2, float)
    if tier == "connectivity":
        plant2, tasks2, kw2, ls2, ss2, basis_s, keep2, n_dereg = rb.degrade(plant, tasks, kw, ls, ss, failed_edges, failed_node)
        assert list(keep2) == keep
        return dict(plant=plant2, tasks=tasks2, kw=kw2, ls=ls2, ss=ss2, basis_s=basis_s, keep=keep,
                    n_relations=plant2.cx.n_faces, transform=None, B2t=np.asarray(plant2.cx.B2, float),
                    own_c=False)
    t0 = time.perf_counter()
    if True:
        touched = [f for f in range(cx.n_faces) if np.any(np.abs(B2[F, f]) > 0)] if F else []
        untouched = [f for f in range(cx.n_faces) if f not in touched]
        cols = [np.eye(cx.n_faces)[:, f] for f in untouched]
        if touched:
            Nt = null_space(B2[np.ix_(F, touched)]) if F else np.eye(len(touched))
            for j in range(Nt.shape[1]):
                y = np.zeros(cx.n_faces); y[touched] = Nt[:, j]; cols.append(y)
        T = np.array(cols) if cols else np.zeros((0, cx.n_faces))
        B2t = (B2 @ T.T)[keep, :]
    edges = [cx.edges[k] for k in keep]
    cx2 = CellComplex(cx.n_nodes, edges, [])
    r = B2t.shape[1]
    cx2.faces = [tuple() for _ in range(r)]
    cx2.B2 = B2t
    if r:
        res = float(np.max(np.abs(cx2.B1 @ B2t))) if B2t.size else 0.0
        if tier == "implied":
            assert res < 1e-8, f"implied relations are not closed rings: {res}"
    H2 = harmonic_basis(cx2)
    basis_s = time.perf_counter() - t0
    servers = [s for s in plant.servers if s != failed_node]
    gateways = [g for g in plant.gateways if g != failed_node]
    plant2 = Plant(cx2, plant.server_speed, plant.server_capacity, np.asarray(plant.link_capacity)[keep],
                   list(plant.workflows), gateways, servers)
    kw2 = dict(kw); kw2["precomputed_harmonic"] = H2
    return dict(plant=plant2, tasks=list(tasks), kw=kw2, ls=np.asarray(ls)[keep], ss=ss, basis_s=basis_s,
                keep=keep, n_relations=r, transform=T, B2t=B2t, own_c=True, B2_orig=B2,
                n_faces_orig=cx.n_faces)


def make_engine(m):
    eng = r6_engine(m["plant"], m["kw"], m["ls"], m["ss"])
    if m["own_c"]:
        B2, T, nf = m["B2_orig"], m["transform"], m["n_faces_orig"]
        n_nodes = m["plant"].cx.n_nodes

        def _commodities(tasks, placement, _eng=eng):
            out = []
            for task, server in zip(tasks, placement):
                vol = _eng._task_volume(task)
                b = np.zeros(n_nodes); b[task.origin] -= vol; b[int(server)] += vol
                q = np.zeros(nf)
                if task.workflow_id < nf:
                    q[task.workflow_id] = _eng.control_fraction * vol
                c = T @ (B2.T @ (B2 @ q))
                out.append(CommodityDemand(b=b, c=c if c.size else None, name=f"task-{task.task_id}"))
            return out
        eng._commodities = _commodities
    return eng


def verify(m, eng, tasks, placement, X):
    coms = eng._commodities(tasks, placement)
    B1 = np.asarray(m["plant"].cx.B1, float); B2t = m["B2t"]
    worst = 0.0
    for com, x in zip(coms, X):
        scale = max(1.0, float(np.max(np.abs(com.b))))
        worst = max(worst, float(np.max(np.abs(B1 @ x - com.b))) / scale)
        if B2t.shape[1]:
            worst = max(worst, float(np.max(np.abs(B2t.T @ x - com.c))) / scale)
    return worst


def reroute_tier(m, placement):
    eng = make_engine(m)
    ordered = tuple(sorted(m["tasks"], key=lambda t: (t.arrival, t.task_id)))
    t0 = time.perf_counter()
    ev = exact_evaluate(eng, ordered, tuple(placement), max(t.arrival for t in ordered))
    ms = 1e3 * (time.perf_counter() - t0)
    if not ev.feasible:
        return False, np.inf, ms, np.nan
    res = verify(m, eng, ordered, placement, np.asarray(ev.routing.X))
    return res <= RES_TOL, float(ev.objective), ms, res


def redecide_tier(m):
    eng = make_engine(m)
    t0 = time.perf_counter()
    try:
        b = eng.decide_batch(m["tasks"])
    except InfeasibleBatchError:
        return False, np.inf, time.perf_counter() - t0, np.nan, 0
    s = time.perf_counter() - t0
    ordered = sorted(m["tasks"], key=lambda t: (t.arrival, t.task_id))
    order = {d.task_id: d for d in b.decisions}
    pl = tuple(order[t.task_id].server for t in ordered)
    X = np.vstack([order[t.task_id].commodity_flow for t in ordered])
    res = verify(m, eng, ordered, pl, X)
    ok = bool(np.isfinite(b.objective)) and res <= RES_TOL
    return ok, float(b.objective), s, res, int(b.certified_optimal)


def classify(B2, F):
    nf = B2.shape[1]
    if not F or nf == 0:
        return dict(rel_intact=nf, rel_merged=0, rel_dropped=0, event_category="strict")
    touched = [f for f in range(nf) if np.any(np.abs(B2[F, f]) > 0)]
    if not touched:
        return dict(rel_intact=nf, rel_merged=0, rel_dropped=0, event_category="strict")
    N = null_space(B2[np.ix_(F, touched)])
    absorbed = [f for j, f in enumerate(touched) if N.size and np.max(np.abs(N[j, :])) > 1e-9]
    dropped = len(touched) - len(absorbed)
    return dict(rel_intact=nf - len(touched), rel_merged=len(absorbed), rel_dropped=dropped,
                event_category="degraded" if dropped == 0 else "relation lost")


def events(plant, tasks, placement, X, rng):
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
        if rb.connected(cx.n_nodes, e2, [t.origin for t in tasks] + list(plant.servers)):
            scen.append(("2 links", (int(a), int(b)), None)); n2 += 1
    for s in plant.servers:
        if s in placement:
            scen.append(("server node", (), int(s)))
    protected = set(plant.servers) | {t.origin for t in tasks}
    must = [t.origin for t in tasks] + list(plant.servers)
    cand = []
    for v in sorted(G.nodes):
        if v in protected:
            continue
        inc = [k for k, (i, j) in enumerate(cx.edges) if v in (i, j)]
        if not inc or np.max(np.abs(X[:, inc])) <= 1e-7:
            continue
        e2 = [e for e in cx.edges if v not in e]
        if rb.connected(cx.n_nodes, e2, must):
            cand.append(int(v))
    trng = np.random.default_rng(1000 + len(cand))
    for v in (trng.choice(cand, size=min(3, len(cand)), replace=False) if cand else []):
        scen.append(("transit switch", (), int(v)))
    return scen


def run(rng_seed=7):
    rows = []
    rng = np.random.default_rng(rng_seed)
    for name, seed, plant, tasks, kw, ls, ss in rb.instances():
        eng = r6_engine(plant, kw, ls, ss)
        try:
            base = eng.decide_batch(tasks)
        except InfeasibleBatchError:
            print(name, seed, "SKIP (intact batch certified infeasible)", flush=True)
            continue
        order = {d.task_id: d for d in base.decisions}
        tid = [t.task_id for t in sorted(tasks, key=lambda t: (t.arrival, t.task_id))]
        placement = tuple(order[t].server for t in tid)
        X = np.vstack([order[t].commodity_flow for t in tid])
        cx = plant.cx
        B2 = np.asarray(cx.B2, float)
        for kind, fe, fn in events(plant, tasks, placement, X, rng):
            failed = set(fe)
            if fn is not None:
                failed |= {k for k, (i, j) in enumerate(cx.edges) if fn in (i, j)}
            cls = classify(B2, sorted(failed))
            row = dict(instance=name, seed=seed, scenario=kind, failed_node=fn, failed_links=len(failed),
                       relations=cx.n_faces, K=len(tasks), nominal_objective=float(base.objective), **cls)
            server_dead = fn is not None and fn in placement
            models = {}
            for tier in TIERS:
                models[tier] = tier_model(plant, tasks, kw, ls, ss, fe, fn, tier)
                row[f"{tier}_relations"] = models[tier]["n_relations"]
                row[f"{tier}_basis_ms"] = 1e3 * models[tier]["basis_s"]
            stage1 = None
            if not server_dead:
                for tier in TIERS:
                    ok, obj, ms, res = reroute_tier(models[tier], placement)
                    row.update({f"reroute_{tier}_ok": int(ok), f"reroute_{tier}_obj": obj,
                                f"reroute_{tier}_ms": ms, f"reroute_{tier}_res": res})
                    if ok:
                        stage1 = tier
                        break
            row["stage1_model"] = stage1 or ("n/a (server lost)" if server_dead else "none")
            stage2 = None
            if stage1 != "implied":
                for tier in TIERS:
                    ok, obj, sec, res, closed = redecide_tier(models[tier])
                    row.update({f"redecide_{tier}_ok": int(ok), f"redecide_{tier}_obj": obj,
                                f"redecide_{tier}_s": sec, f"redecide_{tier}_closed": closed,
                                f"redecide_{tier}_res": res})
                    if ok:
                        stage2 = tier
                        break
            row["stage2_model"] = stage2 or ("not needed" if stage1 == "implied" else "none")
            reached = [t for t in (stage1, stage2) if t in TIERS]
            best = min(reached, key=TIERS.index) if reached else None
            if best == "implied":
                row["recovery"] = {"strict": "strict", "degraded": "degraded"}.get(cls["event_category"], "connectivity")
            elif best == "connectivity":
                row["recovery"] = "connectivity"
            else:
                row["recovery"] = "not recovered"
            row["recovered_by"] = "re-route" if stage1 == best and best else ("re-decision" if best else "-")
            rows.append(row)
            print(name, seed, kind, fe, fn, cls["event_category"],
                  "stage1:", row["stage1_model"], "stage2:", row["stage2_model"], "->", row["recovery"], flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-seeds", type=int, nargs="+", default=[8110, 8111, 8112, 8113, 8114, 8115])
    ap.add_argument("--genind-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--no-genesis", action="store_true")
    ap.add_argument("--out", default="r8_recovery_tiers_rows.csv")
    a = ap.parse_args()
    rb.GRID_SEEDS, rb.GENIND_SEEDS, rb.USE_GENESIS = tuple(a.grid_seeds), tuple(a.genind_seeds), not a.no_genesis
    df = run()
    df.to_csv(OUTPUT_DIR / a.out, index=False)
    print(df.groupby(["scenario", "event_category", "recovery"]).size().to_string())


if __name__ == "__main__":
    main()

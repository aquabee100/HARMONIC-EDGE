from __future__ import annotations

import argparse
import zlib

import networkx as nx
import numpy as np
import pandas as pd

import r8_robust as R
from r8_common import OUTPUT_DIR
from harmonic_coop.dynamic_offloading import InfeasibleBatchError


def make_samplers(cx):
    G = nx.Graph(); G.add_nodes_from(range(cx.n_nodes)); G.add_edges_from(cx.edges)
    comms = list(nx.algorithms.community.greedy_modularity_communities(G))
    node_c = {v: i for i, c in enumerate(comms) for v in c}
    group = np.array([node_c[min(i, j)] for i, j in cx.edges])
    ng = len(comms)
    bet = nx.edge_betweenness_centrality(G)
    b = np.array([bet.get((i, j), bet.get((j, i), 0.0)) for i, j in cx.edges])
    backbone = b >= np.quantile(b, 0.75)
    m = cx.n_edges

    def cell(a):
        def f(rng, rho, n):
            Zg = rng.uniform(0, 1, size=(n, ng)); Ze = rng.uniform(0, 1, size=(n, m))
            return rho * (a * Zg[:, group] + (1 - a) * Ze)
        return f

    def bb(rng, rho, n):
        Z = rng.uniform(0, 1, size=(n, 1)); Ze = rng.uniform(0, 1, size=(n, m))
        return rho * np.where(backbone[None, :], Z, Ze)

    def burst(rng, rho, n):
        on = rng.uniform(0, 1, size=(n, 1)) < 0.1
        hi = rng.uniform(0.75, 1.0, size=(n, m)); lo = rng.uniform(0, 1, size=(n, m))
        return rho * np.where(on, hi, lo)

    def iid(rng, rho, n):
        return rng.uniform(0, rho, size=(n, m))
    return {"U1 independent": iid, "U2 cell (a=0.5)": cell(0.5), "U3 cell (a=0.9)": cell(0.9),
            "U4 backbone": bb, "U5 bursts": burst}, dict(cells=ng, backbone_links=int(backbone.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--design", type=int, default=400)
    ap.add_argument("--out", default="r8_robust_correlated_rows.csv")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--designs", nargs="*", default=None,
                    help="design keys to run")
    ap.add_argument("--tag", default="", help="output file suffix")
    a = ap.parse_args()
    path = OUTPUT_DIR / (a.out.replace(".csv", f"_{a.tag}.csv") if a.tag else
                         (a.out if a.nparts == 1 else a.out.replace(".csv", f"_part{a.part}.csv")))

    def finished():
        keys = set()
        for f in OUTPUT_DIR.glob(a.out.replace(".csv", "*.csv")):
            d0 = pd.read_csv(f)
            n = d0.groupby(["instance", "seed", "rho"]).model.nunique()
            keys |= {(i, int(sd), float(r)) for (i, sd, r), v in n.items() if v == 5}
        return keys
    rows, done_keys = [], set()
    for f in {OUTPUT_DIR / a.out, path}:
        if f.exists():
            prev = pd.read_csv(f)
            done_keys |= {(r["instance"], int(r["seed"]), float(r["rho"])) for r in prev.to_dict("records")}
            if f == path:
                rows = prev.to_dict("records")
    done = set()
    for name, seed, plant, tasks, kw, ls, ss in R.instances([8110, 8111, 8112, 8113, 8114, 8115], [1, 2, 3], True):
        if name.startswith("GeNESIS") and name in done:
            continue
        key = name if name.startswith("GeNESIS") else f"{name}-{seed}"
        if a.designs is not None:
            if key not in a.designs:
                continue
        elif zlib.crc32(key.encode()) % a.nparts != a.part:
            continue
        try:
            plant, tasks, util = R.calibrate(plant, tasks, kw, ls, ss)
        except InfeasibleBatchError:
            continue
        done.add(name)
        samplers, info = make_samplers(plant.cx)
        for rho in a.rhos:
            if (name, seed, rho) in done_keys or (name, seed, rho) in finished():
                continue
            plans = {}
            for pol in ("nominal", "headroom"):
                c = R.committed(plant, kw, ls, ss, tasks, pol, rho)
                if c:
                    plans[pol] = (c[0], c[1], c[2], 0)
            rob, inf = R.robust_decide(plant, tasks, kw, ls, ss, rho, a.design, 0.10, 0.01,
                                       np.random.default_rng([seed, int(1000 * rho), 1]), early_stop=True)
            if rob is not None:
                plans["robust (designed U1)"] = (rob[0], np.asarray(rob[1].routing.X), float(rob[1].objective),
                                                 int(not inf["fallback"]))
            for mi, (mname, smp) in enumerate(samplers.items()):
                pl_here = dict(plans)
                if mname != "U1 independent":
                    rob2, inf2 = R.robust_decide(plant, tasks, kw, ls, ss, rho, a.design, 0.10, 0.01,
                                                 np.random.default_rng([seed, int(1000 * rho), 11 + mi]),
                                                 early_stop=True, sampler=smp)
                    if rob2 is not None:
                        pl_here["robust (designed true)"] = (rob2[0], np.asarray(rob2[1].routing.X),
                                                             float(rob2[1].objective), int(not inf2["fallback"]))
                else:
                    if "robust (designed U1)" in plans:
                        pl_here["robust (designed true)"] = plans["robust (designed U1)"]
                for pol, (pl, X, obj, cert) in pl_here.items():
                    ev = R.evaluate(plant, kw, ls, ss, tasks, pl, X, rho, a.draws,
                                    np.random.default_rng([seed, int(1000 * rho), 100 + mi]), sampler=smp,
                                    redecide=not name.startswith("GeNESIS"))
                    g = pd.DataFrame(ev)
                    rows.append(dict(instance=name, seed=seed, rho=rho, model=mname, policy=pol,
                                     certified=cert, nominal_objective=obj,
                                     no_recourse=float(1 - g.recourse_feasible.mean()),
                                     overload=float(g.overload.mean()), deadlines_met=int(g.deadlines_met.sum()),
                                     tasks=int(g.K.sum()), deferred=int(g.deferred.sum()), draws=len(g),
                                     deadlines_counted=int(not name.startswith("GeNESIS")), **info))
                print(name, seed, rho, mname, {p: round(r["no_recourse"], 3) for p, r in
                                               ((r["policy"], r) for r in rows[-len(pl_here):])}, flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    main()

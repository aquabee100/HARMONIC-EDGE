from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from r8_common import OUTPUT_DIR, batch_row, canonical_objective, placement_in_task_order, force_full_routing, instrument_routing, r6_engine
from r8_component_ablation import GENERIC
from r8_topologies import (GENESIS_PLANTS, build_complex, build_instance_from_topology, describe, genesis,
                           genind, mesh, ringofrings)
from r6_m3_mechanism_campaign import r5_engine
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.final_policy import R5A8_TAIL_LATENCY_WEIGHT
from harmonic_coop.published_baselines_r7 import (PublishedBaselineEngineR7,
                                                  WorkflowConstrainedPublishedEngineR7)
from harmonic_coop.dynamic_offloading import InfeasibleBatchError

FAMILIES = {
    "GENIND-S": (genind, {}),
    "GENIND-L": (genind, dict(n_backbone=8, n_cells=10)),
    "Ring-of-rings": (ringofrings, {}),
    "Mesh-40": (mesh, {}),
    "Mesh-70": (mesh, dict(n=70, radius=0.15)),
    "GeNESIS-SWaT": (None, "SWaT"),
    "GeNESIS-EPIC": (None, "EPIC"),
    "GeNESIS-SWaT-rings": (None, "SWaTrings"),
    "GeNESIS-SWaT-mixed": (None, "SWaTmixed"),
    "GeNESIS-EPIC-deep": (None, "EPICdeep"),
    "GeNESIS-EPIC-wide": (None, "EPICwide"),
}


def family_members(fam, seeds):
    fn, fkw = FAMILIES[fam]
    if fn is None:
        for name in GENESIS_PLANTS:
            if name.startswith(fkw + "_"):
                yield int(name.split("_")[1].split("-")[0]), genesis(name)
    else:
        for seed in seeds:
            yield seed, fn(seed, **fkw)
BASELINES = ("data_msga_sahni2019", "mhmt_pco_sahni2021", "tors_li2025", "maxmin_braun2001")


def baseline_engine(cls, plant, kw, ls, ss, method, seed):
    k = dict(kw)
    k.update(split_infeasible_batches=True, invariant_edge_tol=1e-10, tail_latency_weight=R5A8_TAIL_LATENCY_WEIGHT)
    mode = "harmonic" if cls is WorkflowConstrainedPublishedEngineR7 else "particular"
    eng = cls(plant, published_mode=method, solver_mode=mode, rng_seed=seed, adaptation_coordinate_passes=0, **k)
    eng._link_available = np.asarray(ls, float).copy()
    eng._server_available = np.asarray(ss, float).copy()
    return eng


FULL_ROUTE_SAMPLES = 0
OUT_NAME = "r8_topology_rows.csv"


def sampled_routing_ratio(plant, kw, ls, ss, tasks, n, seed, meta):
    from r8_common import exact_evaluate
    rng = np.random.default_rng(seed)
    ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    t_dec = max(t.arrival for t in ordered)
    eh = instrument_routing(r6_engine(plant, kw, ls, ss))
    ef = instrument_routing(force_full_routing(r6_engine(plant, kw, ls, ss)))
    for _ in range(n):
        pl = tuple(int(x) for x in rng.choice(plant.servers, size=len(ordered)))
        exact_evaluate(eh, ordered, pl, t_dec)
        exact_evaluate(ef, ordered, pl, t_dec)
    r = dict(meta)
    r.update(variant="Certified, full edge-space routing", sampled=n,
             routing_time_s=ef._r8_routing_s, routing_calls=ef._r8_routing_calls,
             harmonic_routing_time_s=eh._r8_routing_s, harmonic_routing_calls=eh._r8_routing_calls,
             objective=float("nan"), wall_time_s=float("nan"))
    return r


def certified_row(eng, tasks, **meta):
    if not hasattr(eng, "_r8_routing_s"):
        instrument_routing(eng)
    t0 = time.perf_counter()
    b = eng.decide_batch(tasks)
    r = batch_row(b, family="r8_topology", variant=meta["variant"], regime=meta["regime"], seed=meta["seed"],
                  K=len(tasks), n_servers=4)
    r.update(meta)
    r["wall_time_s"] = time.perf_counter() - t0
    r["routing_time_s"] = eng._r8_routing_s
    r["routing_calls"] = eng._r8_routing_calls
    r["placement"] = ";".join(map(str, placement_in_task_order(b, tasks)))
    return r, b


def run(families, seeds, regimes, K, budget):
    rows, topo_rows = [], []
    done = set()
    out_path = OUTPUT_DIR / OUT_NAME
    if out_path.exists():
        prev = pd.read_csv(out_path)
        rows = prev.to_dict("records")
        done = set(zip(prev.topology, prev.seed.astype(int), prev.regime))
        print("resuming; instances already done:", len(done), flush=True)
    for fam in families:
        for seed, topo in family_members(fam, seeds):
            d = describe(topo); d.update(name=fam, seed=seed); topo_rows.append(d)
            cx = build_complex(topo)
            t0 = time.perf_counter(); Hs = harmonic_basis(cx); basis_s = time.perf_counter() - t0
            for regime in regimes:
                if (fam, int(seed), regime) in done:
                    continue
                plant, tasks, kw, ls, ss = build_instance_from_topology(topo, seed, regime, K, cx=cx, Hs=Hs)
                meta = dict(topology=fam, seed=seed, regime=regime, n_edges=cx.n_edges, beta_1=Hs.beta_1,
                            basis_s=basis_s)
                try:
                    full, fb = certified_row(r6_engine(plant, kw, ls, ss, time_budget=budget), tasks,
                                             variant="Certified", **meta)
                except InfeasibleBatchError as exc:
                    print(fam, seed, regime, "SKIP: batch certified infeasible:", exc, flush=True)
                    rows.append({**meta, "variant": "instance infeasible"})
                    pd.DataFrame(rows).to_csv(OUTPUT_DIR / OUT_NAME, index=False)
                    continue
                rows.append(full)
                def guarded(make, variant):
                    eng = make()
                    try:
                        return certified_row(eng, tasks, variant=variant, **meta)
                    except InfeasibleBatchError as exc:
                        r = dict(meta, variant=variant, objective=float("inf"), certified_optimal=0, wall_time_s=float("nan"),
                                 complete_evaluations=float("nan"), no_incumbent=1, note=str(exc)[:80],
                                 routing_time_s=getattr(eng, "_r8_routing_s", float("nan")),
                                 routing_calls=getattr(eng, "_r8_routing_calls", float("nan")))
                        return r, None

                if FULL_ROUTE_SAMPLES:
                    ffr = sampled_routing_ratio(plant, kw, ls, ss, tasks, FULL_ROUTE_SAMPLES, seed, meta)
                else:
                    ffr, _ = guarded(lambda: force_full_routing(r6_engine(plant, kw, ls, ss, time_budget=budget)),
                                     "Certified, full edge-space routing")
                rows.append(ffr)
                gen, _ = guarded(lambda: r6_engine(plant, kw, ls, ss, overrides=GENERIC, time_budget=budget), "Generic B&B")
                rows.append(gen)
                fast, fb = guarded(lambda: r5_engine(plant, kw, ls, ss), "Fast")
                if fb is not None:
                    fast["reported_objective"] = fast["objective"]
                    fast["objective"] = canonical_objective(plant, kw, ls, ss, tasks, placement_in_task_order(fb, tasks))
                rows.append(fast)
                for m in BASELINES:
                    for scope, cls in (("registered", WorkflowConstrainedPublishedEngineR7),
                                       ("native", PublishedBaselineEngineR7)):
                        eng = baseline_engine(cls, plant, kw, ls, ss, m, seed)
                        t0 = time.perf_counter()
                        try:
                            b = eng.decide_batch(tasks)
                            pl = placement_in_task_order(b, tasks)
                            wf = max((dd.workflow_violation for dd in b.decisions), default=0.0)
                            obj = canonical_objective(plant, kw, ls, ss, tasks, pl)
                            ok = bool(np.isfinite(obj))
                        except InfeasibleBatchError:
                            obj, ok, wf, pl = float("inf"), False, float("nan"), ()
                        rows.append({**meta, "variant": f"{m} [{scope}]", "objective": obj, "feasible": int(ok),
                                     "workflow_violation": wf, "placement": ";".join(map(str, pl)), "wall_time_s": time.perf_counter() - t0})
                for r in rows[-12:]:
                    r["certified_objective"] = full["objective"]
                    r["rel_gap_vs_certified_pct"] = 100 * (r["objective"] - full["objective"]) / abs(full["objective"])
                print(fam, seed, regime, f"E={cx.n_edges} b1={Hs.beta_1}",
                      f"cert evals={full['complete_evaluations']} t={full['wall_time_s']:.2f} closed={full['certified_optimal']}",
                      f"| full-route t={ffr['wall_time_s']:.2f}",
                      f"| generic evals={gen['complete_evaluations']} closed={gen['certified_optimal']} t={gen['wall_time_s']:.1f}",
                      f"| fast gap={fast['rel_gap_vs_certified_pct']:.4f}%", flush=True)
                pd.DataFrame(rows).to_csv(OUTPUT_DIR / OUT_NAME, index=False)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / OUT_NAME, index=False)
    pd.DataFrame(topo_rows).to_csv(OUTPUT_DIR / OUT_NAME.replace("rows", "descriptions"), index=False)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--budget", type=float, default=60.0)
    ap.add_argument("--full-route-samples", type=int, default=0)
    ap.add_argument("--out", default="r8_topology_rows.csv")
    args = ap.parse_args()
    global FULL_ROUTE_SAMPLES, OUT_NAME
    FULL_ROUTE_SAMPLES, OUT_NAME = args.full_route_samples, args.out
    run(args.families, args.seeds, ("tight", "very_tight_loaded"), args.K, args.budget)


if __name__ == "__main__":
    main()

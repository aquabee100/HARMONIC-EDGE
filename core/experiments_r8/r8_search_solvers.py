from __future__ import annotations

import argparse
import time
import types

import numpy as np
import pandas as pd

from r8_common import (OUTPUT_DIR, AuditSpec, batch_row, build_instance, canonical_objective,
                       placement_in_task_order, instrument_routing, r6_engine)
from r8_component_ablation import GENERIC
from r8_routing_baselines import conic_solve, cycle_basis_matrix
from r8_topologies import build_complex, build_instance_from_topology
from r8_topology_generalization import family_members
from r4a4_strong_baselines_scaling import PeakRSSSampler
from harmonic_coop.dynamic_offloading import InfeasibleBatchError
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import MultiCommoditySolution, equality_violation


def use_conic_routing(engine, mode, retry=False):
    orig = engine._solve_routing
    engine._conic_errors = 0
    engine._conic_solve_s = 0.0
    engine._cycle_C = None

    def wrapped(self, commodities, cost, warm_alpha=None, solver_tol=None, mode_override=None):
        active = self.solver_mode if mode_override is None else mode_override
        if active != "harmonic":
            return orig(commodities, cost, warm_alpha=warm_alpha, solver_tol=solver_tol, mode_override=mode_override)
        cx = self.plant.cx
        cap = self._batch_capacity()
        bs = np.vstack([np.asarray(c.b, float) for c in commodities])
        cs = (np.vstack([np.zeros(cx.n_faces) if c.c is None else np.asarray(c.c, float) for c in commodities])
              if cx.n_faces else None)
        Xp = self._particular_operator.solve_many(bs, cs)
        if mode == "cycle" and self._cycle_C is None:
            self._cycle_C = cycle_basis_matrix(cx)
        t0 = time.perf_counter()
        X, info = conic_solve(cx, list(commodities), cost, cap, mode, X_p=Xp, C=self._cycle_C, retry=retry)
        self._conic_solve_s += info["solve_s"] if np.isfinite(info["solve_s"]) else 0.0
        if info["status"] == "solver_error":
            self._conic_errors += 1
        K = len(commodities)
        beta = self.beta_1
        ok = X is not None
        Xo = X if ok else Xp
        load = cost.load(Xo)
        return MultiCommoditySolution(
            X=Xo, X_p=Xp, alpha=np.zeros((K, beta)), load=load,
            objective=float(cost.value(Xo)) if ok else float("inf"), success=ok, status=info["status"],
            method=f"clarabel_{mode}", beta_1=beta, n_commodities=K, n_edges=cx.n_edges,
            capacity_violation=float(np.max(np.maximum(load - cap, 0.0))),
            equality_violation=float(equality_violation(cx, list(commodities), Xo)),
            solve_time_s=time.perf_counter() - t0, iterations=int(info["iters"]) if np.isfinite(info["iters"]) else 0)

    engine._solve_routing = types.MethodType(wrapped, engine)
    return engine


VARIANTS = {
    "A harmonic/SQP, Certified": (None, {}),
    "B full/sparse IPM, Certified": ("full", {}),
    "C cycle/sparse IPM, Certified": ("cycle", {}),
    "D full/sparse IPM, generic B&B": ("full", GENERIC),
}


def cases():
    for K in (4, 5):
        for seed in (8110, 8111, 8112, 8113, 8114):
            plant, tasks, kw, ls, ss = build_instance(AuditSpec(K=K, n_servers=4), seed, "tight")
            yield dict(family="S16 grid", seed=seed, K=K), (plant, tasks, kw, ls, ss)
    for fam, members in (("Mesh-70", 5), ("GeNESIS-SWaT-mixed", 4), ("GeNESIS-EPIC-wide", 4)):
        for i, (seed, topo) in enumerate(family_members(fam, range(1, 7))):
            if i >= members:
                break
            cx = build_complex(topo); Hs = harmonic_basis(cx)
            plant, tasks, kw, ls, ss = build_instance_from_topology(topo, seed, "tight", 4, cx=cx, Hs=Hs)
            yield dict(family=fam, seed=seed, K=4), (plant, tasks, kw, ls, ss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=60.0)
    ap.add_argument("--out", default="r8_search_solvers_rows.csv")
    a = ap.parse_args()
    path = OUTPUT_DIR / a.out
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["family"], int(r["seed"]), int(r["K"]), r["variant"]) for r in rows}
    for meta, (plant, tasks, kw, ls, ss) in cases():
        for vname, (mode, overrides) in VARIANTS.items():
            if (meta["family"], int(meta["seed"]), int(meta["K"]), vname) in done:
                continue
            r = dict(meta, variant=vname, n_edges=plant.cx.n_edges)
            with PeakRSSSampler() as mem:
                t0 = time.perf_counter()
                eng = r6_engine(plant, kw, ls, ss, overrides=overrides, time_budget=a.budget)
                if mode:
                    use_conic_routing(eng, mode)
                instrument_routing(eng)
                try:
                    b = eng.decide_batch(tasks)
                    wall = time.perf_counter() - t0
                    br = batch_row(b, family="r8_search_solvers", variant=vname, regime="tight", seed=meta["seed"],
                                   K=meta["K"], n_servers=len(plant.servers))
                    pl = placement_in_task_order(b, tasks)
                    r.update(status="decided", wall_time_s=wall, complete_evaluations=br["complete_evaluations"],
                             certified_optimal=int(br["certified_optimal"]), certified_gap=br.get("certified_gap"),
                             objective=canonical_objective(plant, kw, ls, ss, tasks, pl),
                             placement=";".join(map(str, pl)))
                except InfeasibleBatchError:
                    r.update(status="certified infeasible", wall_time_s=time.perf_counter() - t0)
            r.update(routing_time_s=eng._r8_routing_s, routing_calls=eng._r8_routing_calls,
                     conic_solver_s=getattr(eng, "_conic_solve_s", np.nan),
                     conic_errors=getattr(eng, "_conic_errors", 0), peak_rss_mb=mem.delta_bytes / 2**20)
            rows.append(r)
            pd.DataFrame(rows).to_csv(path, index=False)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                   if k in ("family", "seed", "K", "variant", "status", "wall_time_s", "complete_evaluations",
                            "certified_optimal", "objective", "conic_errors")}, flush=True)


if __name__ == "__main__":
    main()

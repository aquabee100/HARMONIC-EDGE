from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd

from r8_common import OUTPUT_DIR, exact_evaluate, r6_engine
from r8_certificate_audit import grid_cases, topo_cases
from r8_search_solvers import use_conic_routing

TIE = 1e-6


def landscape(eng, tasks, cache, dt):
    J = {}
    for pl in itertools.product(*cache.candidate_lists):
        pl = tuple(int(x) for x in pl)
        n0 = getattr(eng, "_conic_errors", 0)
        ev = exact_evaluate(eng, tasks, pl, dt)
        err = getattr(eng, "_conic_errors", 0) > n0
        J[pl] = (float(ev.objective) if ev.feasible else np.inf, err)
    return J


def main():
    seeds = [8110, 8111, 8112, 8113, 8114, 8115]
    regimes = ("tight", "very_tight_loaded")
    inf = pd.read_csv(OUTPUT_DIR / "r8_topology_rows_merged.csv")
    inf_list = [tuple(r) for r in inf[inf.variant == "instance infeasible"][["topology", "seed", "regime"]]
                .itertuples(index=False)]
    cases = itertools.chain(grid_cases([3, 4, 5], seeds, regimes, [8110, 8111]),
                            topo_cases(["GENIND-S", "Ring-of-rings", "Mesh-40", "GeNESIS-SWaT", "GeNESIS-EPIC"],
                                       3, regimes, 4, inf_list))
    path = OUTPUT_DIR / "r8_certificate_followup_rows.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["family"], int(r["seed"]), r["regime"], int(r["K"])) for r in rows}
    for meta, (plant, kw, ls, ss, tasks) in cases:
        key = (meta["family"], int(meta["seed"]), meta["regime"], int(meta["K"]))
        if key in done:
            continue
        done.add(key)
        t0 = time.perf_counter()
        tasks = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
        dt = max(t.arrival for t in tasks)
        e1 = r6_engine(plant, kw, ls, ss)
        cache = e1._build_certified_pair_cache(tasks, dt)
        Jh = landscape(e1, tasks, cache, dt)
        e2 = use_conic_routing(r6_engine(plant, kw, ls, ss), "full", retry=True)
        Jr = landscape(e2, tasks, cache, dt)
        pls = list(Jh)
        fh = np.array([np.isfinite(Jh[p][0]) for p in pls]); fr = np.array([np.isfinite(Jr[p][0]) for p in pls])
        err = np.array([Jr[p][1] for p in pls])
        ok = ~err
        both = fh & fr & ok
        rel = [abs(Jh[p][0] - Jr[p][0]) / max(1.0, abs(Jr[p][0])) for p, b in zip(pls, both) if b]
        vals = sorted(Jh[p][0] for p in pls if np.isfinite(Jh[p][0]))
        r = dict(meta, placements=len(pls), feasible_engine=int(fh.sum()), feasible_ref=int((fr & ok).sum()),
                 feasibility_disagreements=int(((fh != fr) & ok).sum()), ref_unresolved=int(err.sum()),
                 max_rel_J_diff=max(rel) if rel else 0.0)
        if vals:
            Js = vals[0]
            best_h = min(pls, key=lambda p: Jh[p][0])
            best_r = min((p for p in pls if ok[pls.index(p)]), key=lambda p: Jr[p][0])
            r.update(J_star=Js, same_optimum=int(best_h == best_r or abs(Jh[best_r][0] - Js) <= TIE * max(1, abs(Js))),
                     ties_with_optimum=int(sum(v - Js <= TIE * max(1, abs(Js)) for v in vals)) - 1,
                     gap_to_second_rel=(vals[1] - Js) / max(1.0, abs(Js)) if len(vals) > 1 else np.nan)
            unresolved_J = [Jh[p][0] for p, e in zip(pls, err) if e]
            r["unresolved_could_be_optimal"] = int(any(np.isfinite(v) and v - Js <= max(rel or [0]) * max(1, abs(Js)) + TIE
                                                       for v in unresolved_J))
        else:
            r.update(J_star=np.inf, same_optimum=np.nan, ties_with_optimum=0, gap_to_second_rel=np.nan,
                     unresolved_could_be_optimal=0)
        r["seconds"] = time.perf_counter() - t0
        rows.append(r)
        pd.DataFrame(rows).to_csv(path, index=False)
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()

import itertools
import pandas as pd
from r8_common import OUTPUT_DIR, exact_evaluate, r6_engine, placement_in_task_order
from r8_certificate_audit import grid_cases, topo_cases
from r8_search_solvers import use_conic_routing
from harmonic_coop.dynamic_offloading import InfeasibleBatchError

seeds = [8110, 8111, 8112, 8113, 8114, 8115]
regimes = ("tight", "very_tight_loaded")
cases = itertools.chain(grid_cases([3, 4, 5], seeds, regimes, [8110, 8111]),
                        topo_cases(["GENIND-S", "Ring-of-rings", "Mesh-40", "GeNESIS-SWaT", "GeNESIS-EPIC"], 3, regimes, 4, []))
rows, done = [], set()
for meta, (plant, kw, ls, ss, tasks) in cases:
    key = (meta["family"], meta["seed"], meta["regime"], meta["K"])
    if key in done:
        continue
    done.add(key)
    try:
        b = r6_engine(plant, kw, ls, ss).decide_batch(list(tasks))
    except InfeasibleBatchError:
        continue
    o = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    pl = tuple(int(x) for x in placement_in_task_order(b, o))
    dt = max(t.arrival for t in o)
    jh = exact_evaluate(r6_engine(plant, kw, ls, ss), o, pl, dt).objective
    jr = exact_evaluate(use_conic_routing(r6_engine(plant, kw, ls, ss), "full", retry=True), o, pl, dt).objective
    rows.append(dict(meta, J_engine=jh, J_ref=jr, rel_diff=abs(jh - jr) / max(1.0, abs(jr))))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUTPUT_DIR / "r8_certificate_optimum_J_rows.csv", index=False)
print("max rel diff at optimum:", max(r["rel_diff"] for r in rows), len(rows))

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

import r8_robust as R
from r8_common import OUTPUT_DIR, exact_evaluate, r6_engine
from harmonic_coop.dynamic_offloading import InfeasibleBatchError

REF = OUTPUT_DIR


def main(n_design=400, draws=100, rhos=(0.1, 0.2, 0.3)):
    study = pd.read_csv(REF / "r8_robust_rows.csv")
    fb = study[(study.policy == "robust") & (study.fallback == 1)].groupby(["instance", "seed", "rho"]).size().index
    fb = {(i, int(s), float(r)) for i, s, r in fb}
    rows, done = [], set()
    for name, seed, plant, tasks, kw, ls, ss in R.instances([8110, 8111, 8112, 8113, 8114, 8115], [1, 2, 3], True):
        if name.startswith("GeNESIS") and name in done:
            continue
        try:
            plant, tasks, util = R.calibrate(plant, tasks, kw, ls, ss)
        except InfeasibleBatchError:
            continue
        done.add(name)
        eng = r6_engine(plant, kw, ls, ss)
        o = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
        t_dec = max(t.arrival for t in o)
        cache = eng._build_certified_pair_cache(o, t_dec)
        H = np.asarray(eng._harmonic.H, float)
        W = kw["routing_window"]; margin = len(o) * float(eng.smooth_eps)
        C = np.asarray(plant.link_capacity, float)
        allp = [tuple(int(x) for x in p) for p in itertools.product(*cache.candidate_lists)]
        Xp = {pl: np.stack([cache.Xp[k, s] for k, s in enumerate(pl)]) for pl in allp}
        placements = [pl for pl in allp if R.recourse_feasible(Xp[pl], H, C * W - margin)]
        for rho in rhos:
            if (name, seed, rho) not in fb:
                continue
            rng = np.random.default_rng([seed, int(1000 * rho), 1])
            deltas = rng.uniform(0, rho, size=(n_design, plant.cx.n_edges))
            caps = C[None, :] * (1 - deltas) * W - margin
            best = None
            for pl in placements:
                f = sum(not R.recourse_feasible(Xp[pl], H, caps[s]) for s in range(n_design))
                ev = exact_evaluate(eng, o, pl, t_dec)
                if not ev.feasible:
                    continue
                key = (f, float(ev.objective))
                if best is None or key < best[0]:
                    best = (key, pl, ev)
            (f, obj), pl, ev = best
            out = R.evaluate(plant, kw, ls, ss, tasks, pl, np.asarray(ev.routing.X), rho, draws,
                             np.random.default_rng([seed, int(1000 * rho), 2]))
            for r in out:
                r.update(instance=name, seed=seed, rho=rho, policy="least-risk fallback", nominal_objective=obj,
                         design_failures=f)
            rows += out
            g = pd.DataFrame(out)
            print(name, seed, rho, f"F={f}/400 obj={obj:.3f} no-recourse={1 - g.recourse_feasible.mean():.2f} "
                  f"deadlines={g.deadlines_met.sum()}", flush=True)
            pd.DataFrame(rows).to_csv(OUTPUT_DIR / "r8_robust_fallback_rows.csv", index=False)


if __name__ == "__main__":
    main()

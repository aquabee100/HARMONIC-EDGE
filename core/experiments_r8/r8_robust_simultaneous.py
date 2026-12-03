from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

import r8_robust as R
from r8_common import OUTPUT_DIR, r6_engine
from harmonic_coop.dynamic_offloading import InfeasibleBatchError


def main(N=2000, eps=0.10, beta=0.01):
    diag = pd.read_csv(OUTPUT_DIR / "r8_robust_diagnosis_rows.csv")
    target = diag[diag.cause.str.startswith("risk above")]
    want = {(r.instance, int(r.seed), float(r.rho)) for r in target.itertuples()}
    rows, done = [], set()
    for name, seed, plant, tasks, kw, ls, ss in R.instances([8110, 8111, 8112, 8113, 8114, 8115], [1, 2, 3], True):
        if name.startswith("GeNESIS") and name in done:
            continue
        try:
            plant, tasks, util = R.calibrate(plant, tasks, kw, ls, ss)
        except InfeasibleBatchError:
            continue
        done.add(name)
        rhos = [r for (i, s, r) in want if i == name and s == seed]
        if not rhos:
            continue
        eng = r6_engine(plant, kw, ls, ss)
        o = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
        cache = eng._build_certified_pair_cache(o, max(t.arrival for t in o))
        H = np.asarray(eng._harmonic.H, float)
        W = kw["routing_window"]; margin = len(o) * float(eng.smooth_eps)
        C = np.asarray(plant.link_capacity, float)
        allp = [tuple(int(x) for x in p) for p in itertools.product(*cache.candidate_lists)]
        Xp = {pl: np.stack([cache.Xp[k, s] for k, s in enumerate(pl)]) for pl in allp}
        cands = [pl for pl in allp if R.recourse_feasible(Xp[pl], H, C * W - margin)]
        P = len(cands)
        for rho in sorted(rhos):
            rng = np.random.default_rng([seed, int(1000 * rho), 13])
            caps = C[None, :] * (1 - rng.uniform(0, rho, size=(N, plant.cx.n_edges))) * W
            lows = []
            for pl in cands:
                f = sum(not R.recourse_feasible(Xp[pl], H, caps[s]) for s in range(N))
                lows.append(float(beta_dist.ppf(beta / P, f, N - f + 1)) if f > 0 else 0.0)
            rows.append(dict(instance=name, seed=seed, rho=rho, P=P, N=N, min_lower_bound=min(lows),
                             all_above_eps=int(min(lows) > eps)))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "r8_robust_simultaneous_rows.csv", index=False)
    print(df.all_above_eps.sum(), "of", len(df), "designs: every placement above eps simultaneously")


if __name__ == "__main__":
    main()

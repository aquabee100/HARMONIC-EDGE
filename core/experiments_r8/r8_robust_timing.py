from __future__ import annotations

import argparse
import resource
import time

import numpy as np
import pandas as pd

import r8_robust as R
from r8_common import OUTPUT_DIR
from harmonic_coop.dynamic_offloading import InfeasibleBatchError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=int, default=400)
    ap.add_argument("--eps", type=float, default=0.10)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    a = ap.parse_args()
    rows, done = [], set()
    for name, seed, plant, tasks, kw, ls, ss in R.instances([8110, 8111, 8112, 8113, 8114, 8115], [1, 2, 3], True):
        if name.startswith("GeNESIS") and name in done:
            continue
        try:
            plant, tasks, util = R.calibrate(plant, tasks, kw, ls, ss)
        except InfeasibleBatchError:
            continue
        done.add(name)
        for rho in a.rhos:
            out = {}
            for variant, es in (("full", False), ("early-stop", True)):
                R.LP_COUNTER.update(checks=0, lp=0)
                t0 = time.perf_counter()
                rob, info = R.robust_decide(plant, tasks, kw, ls, ss, rho, a.design, a.eps, a.beta,
                                            np.random.default_rng([seed, int(1000 * rho), 1]), early_stop=es)
                wall = time.perf_counter() - t0
                out[variant] = rob[0] if rob else None
                rows.append(dict(instance=name, seed=seed, rho=rho, variant=variant, K=len(tasks),
                                 n_edges=plant.cx.n_edges, P_all=info["P_all"], P=info["P"],
                                 admissible=info["admissible"], fallback=info["fallback"], f_max=info["f_max"],
                                 scenario_checks=info["scenario_checks"], recourse_calls=R.LP_COUNTER["checks"],
                                 lp_solves=R.LP_COUNTER["lp"], design_time_s=wall,
                                 placement=str(rob[0]) if rob else ""))
                print(name, seed, rho, variant, f"t={wall:.2f}s P={info['P']} checks={info['scenario_checks']}",
                      f"lp={R.LP_COUNTER['lp']} adm={info['admissible']}", flush=True)
            rows[-1]["same_as_full"] = int(out["full"] == out["early-stop"])
            pd.DataFrame(rows).to_csv(OUTPUT_DIR / "r8_robust_timing_rows.csv", index=False)
    df = pd.DataFrame(rows)
    df["peak_rss_mb_process"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    df.to_csv(OUTPUT_DIR / "r8_robust_timing_rows.csv", index=False)
    print(df.groupby("variant").design_time_s.describe(percentiles=[.5, .95]).to_string())
    print("peak RSS MB:", df.peak_rss_mb_process.iloc[0])


if __name__ == "__main__":
    main()

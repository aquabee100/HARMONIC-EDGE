from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd

from r8_common import OUTPUT_DIR
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import (particular_flows, solve_multicommodity_full_reference,
                                          solve_multicommodity_harmonic)
from r4a4_strong_baselines_scaling import SCALING_SPECS, build_problem

SCALES = ("G30", "G60_K2", "G60", "G60_K4", "G60_K6", "G100", "G144", "G225")


def run(scales, seeds, repeats, full_cap_edges):
    rows = []
    for name in scales:
        spec = next(s for s in SCALING_SPECS if s.name == name)
        for seed in seeds:
            cx, comms, cost, cap, X_p = build_problem(spec, seed)
            tb = []
            for _ in range(repeats):
                t0 = perf_counter(); H = harmonic_basis(cx); tb.append(perf_counter() - t0)
            K = len(comms)
            tp = []
            for _ in range(repeats):
                t0 = perf_counter(); particular_flows(cx, comms); tp.append(perf_counter() - t0)
            th, ih, tf, itf, trec, objh, objf = [], [], [], [], [], [], []
            for r in range(repeats):
                s = solve_multicommodity_harmonic(cx, comms, cost, cap, harmonic=H, X_p=X_p, max_iter=900, tol=1e-6)
                th.append(s.solve_time_s); ih.append(s.iterations); objh.append(s.objective)
                A = s.alpha
                t0 = perf_counter()
                for _ in range(50):
                    _X = X_p + A @ H.H.T
                trec.append((perf_counter() - t0) / 50)
                if cx.n_edges <= full_cap_edges:
                    f = solve_multicommodity_full_reference(cx, comms, cost, cap, X0=X_p, max_iter=1200, tol=1e-6)
                    tf.append(f.solve_time_s); itf.append(f.iterations); objf.append(f.objective)
            row = {
                "scale": name, "seed": seed, "n_nodes": cx.n_nodes, "n_edges": cx.n_edges, "n_faces": cx.n_faces,
                "beta_1": H.beta_1, "K": K, "dim_full": K * cx.n_edges, "dim_harmonic": K * H.beta_1,
                "basis_ms": 1e3 * median(tb), "particular_ms": 1e3 * median(tp), "harm_solve_ms": 1e3 * median(th), "harm_iters": median(ih),
                "harm_ms_per_iter": 1e3 * median(th) / max(median(ih), 1), "recon_ms": 1e3 * median(trec),
            }
            if tf:
                row.update({
                    "full_solve_ms": 1e3 * median(tf), "full_iters": median(itf),
                    "full_ms_per_iter": 1e3 * median(tf) / max(median(itf), 1),
                    "speedup_solve": median(tf) / median(th),
                    "speedup_per_iter": (median(tf) / max(median(itf), 1)) / (median(th) / max(median(ih), 1)),
                    "speedup_incl_basis_E1": median(tf) / (median(tb) + median(tp) + median(th) + median(trec)),
                    "speedup_incl_basis_particular_E1": median(tf) / (median(tb) + median(tp) + median(th) + median(trec)),
                    "basis_over_full_solve": median(tb) / median(tf),
                    "break_even_E": median(tb) / max(median(tf) - median(tp) - median(th) - median(trec), 1e-12),
                    "rel_obj_gap": abs(median(objh) - median(objf)) / abs(median(objf)),
                })
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=list(SCALES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[600, 601, 602])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--full-cap-edges", type=int, default=300)
    ap.add_argument("--tag", default="", help="write r8_complexity_rows_<tag>.csv only")
    args = ap.parse_args()
    df = run(args.scales, args.seeds, args.repeats, args.full_cap_edges)
    if args.tag:
        df.to_csv(OUTPUT_DIR / f"r8_complexity_rows_{args.tag}.csv", index=False)
        return
    df.to_csv(OUTPUT_DIR / "r8_complexity_rows.csv", index=False)
    s = df.groupby("scale", sort=False).median(numeric_only=True).reset_index()
    s.to_csv(OUTPUT_DIR / "r8_complexity_summary.csv", index=False)
    fit = {}
    for col, dim in (("harm_ms_per_iter", "dim_harmonic"), ("full_ms_per_iter", "dim_full")):
        d = df.dropna(subset=[col])
        p = np.polyfit(np.log(d[dim]), np.log(d[col]), 1)
        fit[col] = p[0]
    pd.DataFrame([fit]).to_csv(OUTPUT_DIR / "r8_complexity_slopes.csv", index=False)
    print(s.to_string(index=False)); print("log-log slopes:", fit)


if __name__ == "__main__":
    main()

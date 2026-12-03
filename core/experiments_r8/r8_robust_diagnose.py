from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

import r8_robust as R
from r8_common import OUTPUT_DIR, r6_engine
from harmonic_coop.dynamic_offloading import InfeasibleBatchError

REF = OUTPUT_DIR


def policy_tables():
    r = pd.read_csv(REF / "r8_robust_rows.csv")
    r = r[r.policy.isin(["nominal", "headroom", "robust"])]
    key = ["instance", "seed", "rho"]
    cert = r[r.policy == "robust"].groupby(key).fallback.first().reset_index()
    cert["certified"] = cert.fallback == 0
    r = r.merge(cert[key + ["certified"]], on=key)
    out = []
    for subset, d in (("all 45 cases", r), ("19 certified cases", r[r.certified]),
                      ("26 non-certified cases", r[~r.certified])):
        for pol, g in d.groupby("policy", sort=False):
            cases = g.groupby(key).nominal_objective.first()
            out.append(dict(subset=subset, policy=pol, cases=len(cases), draws=len(g),
                            no_recourse_pct=100 * (1 - g.recourse_feasible.mean()),
                            overload_pct=100 * g.overload.mean(),
                            deadlines_met=int(g.deadlines_met.sum()), tasks=int(g.K.sum()),
                            deadline_pct=100 * g.deadlines_met.sum() / g.K.sum(),
                            deferred=int(g.deferred.sum()), mean_objective=float(cases.mean())))
    t = pd.DataFrame(out)
    n = r[r.policy == "nominal"].groupby(key).nominal_objective.first()
    b = r[(r.policy == "robust") & r.certified].groupby(key).nominal_objective.first()
    price = (100 * (b / n.loc[b.index] - 1)).describe(percentiles=[.25, .5, .75, .9])
    return t, price


def diagnose(n_design=400, n_diag=2000, eps=0.10, beta=0.01, rhos=(0.1, 0.2, 0.3)):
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
        ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
        cache = eng._build_certified_pair_cache(ordered, max(t.arrival for t in ordered))
        H = np.asarray(eng._harmonic.H, float)
        W = kw["routing_window"]; K = len(ordered)
        margin = K * float(eng.smooth_eps)
        C = np.asarray(plant.link_capacity, float)
        rigid = np.where(np.max(np.abs(H), axis=1) < 1e-10)[0] if H.size else np.arange(plant.cx.n_edges)
        cap_nom = C * W - margin
        allp = [tuple(int(x) for x in p) for p in itertools.product(*cache.candidate_lists)]
        Xp = {pl: np.stack([cache.Xp[k, s] for k, s in enumerate(pl)]) for pl in allp}
        placements = [pl for pl in allp if R.recourse_feasible(Xp[pl], H, cap_nom)]
        P = max(len(placements), 1)
        for rho in rhos:
            rng = np.random.default_rng([seed, int(1000 * rho), 1])
            deltas = rng.uniform(0, rho, size=(n_design, plant.cx.n_edges))
            caps_m = C[None, :] * (1 - deltas) * W - margin
            caps_0 = C[None, :] * (1 - deltas) * W
            stats = []
            for pl in placements:
                L = np.abs(Xp[pl]).sum(0)
                f_m = sum(not R.recourse_feasible(Xp[pl], H, caps_m[s]) for s in range(n_design))
                f_0 = sum(not R.recourse_feasible(Xp[pl], H, caps_0[s]) for s in range(n_design))
                tau_m = 1 - (L[rigid] + margin) / (C[rigid] * W)
                tau_0 = 1 - L[rigid] / (C[rigid] * W)
                lb_m = 1 - float(np.prod(np.clip(tau_m / rho, 0, 1)))
                lb_0 = 1 - float(np.prod(np.clip(tau_0 / rho, 0, 1)))
                stats.append(dict(pl=pl, f_m=f_m, f_0=f_0, lb_m=lb_m, lb_0=lb_0))
            st = pd.DataFrame(stats)
            certified_design = bool((st.f_m.apply(lambda f: R.cp_upper(f, n_design, beta / P)) <= eps).any())
            best = st.sort_values(["f_m", "lb_m"]).iloc[0]
            drng = np.random.default_rng([seed, int(1000 * rho), 7])
            dd = drng.uniform(0, rho, size=(n_diag, plant.cx.n_edges))
            caps_d = C[None, :] * (1 - dd) * W - margin
            f_d = sum(not R.recourse_feasible(Xp[best.pl], H, caps_d[s]) for s in range(n_diag))
            lo = float(beta_dist.ppf(0.005, f_d, n_diag - f_d + 1)) if f_d > 0 else 0.0
            hi = float(beta_dist.ppf(0.995, f_d + 1, n_diag - f_d)) if f_d < n_diag else 1.0
            cert_nd = R.cp_upper(f_d, n_diag, beta / P) <= eps
            cert_no_margin = R.cp_upper(int(st.f_0.min()), n_design, beta / P) <= eps
            min_lb0 = float(st.lb_0.min())
            if certified_design:
                cause = "certified"
            elif min_lb0 > eps:
                cause = "structural (proven)"
            elif lo > eps:
                cause = "risk above target (statistical)"
            elif cert_no_margin:
                cause = "smoothing margin"
            elif cert_nd:
                cause = "sample size"
            else:
                cause = "unresolved (risk near target)"
            rows.append(dict(instance=name, seed=seed, rho=rho, P=P, rigid_links=len(rigid),
                             n_edges=plant.cx.n_edges, certified=int(certified_design),
                             best_fail_design=int(best.f_m), best_fail_design_no_margin=int(st.f_0.min()),
                             min_exact_bound_margin0=min_lb0, min_exact_bound_margin=float(st.lb_m.min()),
                             diag_fail=f_d, diag_rate=f_d / n_diag, diag_lo99=lo, diag_hi99=hi,
                             certified_with_Nd=int(cert_nd), cause=cause))
            print(name, seed, rho, cause, f"best F={int(best.f_m)}/400 diag={f_d}/{n_diag} "
                  f"[{lo:.3f},{hi:.3f}] exactLB={min_lb0:.3f}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-diag", type=int, default=2000)
    a = ap.parse_args()
    t, price = policy_tables()
    t.to_csv(OUTPUT_DIR / "r8_robust_policy_all45.csv", index=False)
    print(t.to_string(index=False)); print("price of robustness (%), certified cases:\n", price.to_string())
    price.to_frame("price_pct").to_csv(OUTPUT_DIR / "r8_robust_price_distribution.csv")
    d = diagnose(n_diag=a.n_diag)
    d.to_csv(OUTPUT_DIR / "r8_robust_diagnosis_rows.csv", index=False)
    print(d.groupby("cause").size().to_string())


if __name__ == "__main__":
    main()

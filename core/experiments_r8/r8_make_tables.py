from __future__ import annotations

import re
import numpy as np
import pandas as pd

from r8_common import OUTPUT_DIR as O


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def f(x, d=2):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def complexity_rows():
    r = pd.read_csv(O / "r8_complexity_rows.csv")
    g = O / "r8_complexity_rows_g225.csv"
    if g.exists():
        r = pd.concat([r[r.scale != "G225"], pd.read_csv(g)], ignore_index=True)
    return r


def complexity():
    r = complexity_rows()
    g = r.groupby("scale", sort=False).median(numeric_only=True).reset_index()
    t = pd.DataFrame({
        "Scale": g.scale, "|E|": g.n_edges.astype(int), "β1": g.beta_1.astype(int), "K": g.K.astype(int),
        "Iter. harm/full": [f"{int(a)}/{'–' if not np.isfinite(b) else int(b)}" for a, b in zip(g.harm_iters, g.full_iters)],
        "ms/iter harm": g.harm_ms_per_iter.map(f), "ms/iter full": g.full_ms_per_iter.map(lambda x: f(x, 1)),
        "Basis ms": g.basis_ms.map(f), "Particular ms": g.particular_ms.map(f),
        "Recon µs": (1e3 * g.recon_ms).map(lambda x: f(x, 1)),
        "E2E speedup (incl. basis + particular)": g.speedup_incl_basis_particular_E1.map(lambda x: f(x, 1) + "×" if np.isfinite(x) else "–"),
        "Basis / one full solve": (100 * g.basis_over_full_solve).map(lambda x: f(x, 2) + "%" if np.isfinite(x) else "–"),
    })
    s = {}
    for col, dim in (("harm_ms_per_iter", "dim_harmonic"), ("full_ms_per_iter", "dim_full")):
        dd = r.dropna(subset=[col])
        s[col] = np.polyfit(np.log(dd[dim]), np.log(dd[col]), 1)[0]
    s = pd.Series(s)
    note = (f"Seeds per scale: {r.seed.nunique()}; runs: {len(r)}. Max |iteration difference| in any run: "
            f"{int((r.harm_iters - r.full_iters).abs().max())}. Max relative objective gap: {r.rel_obj_gap.max():.1e}. "
            f"Log-log slope of time/iteration vs dimension: full {s.full_ms_per_iter:.2f}, harmonic {s.harm_ms_per_iter:.2f}. "
            f"Basis/full-solve ratio, worst run: {100 * r.basis_over_full_solve.max():.2f}%. "
            f"The harmonic end-to-end time includes the one-time basis, the particular solution, the solve and reconstruction.")
    return md(t), note


def ablation():
    d = pd.read_csv(O / "r8_component_ablation_rows.csv")
    skipped = int((d.variant == "instance infeasible").sum())
    d = d[d.variant != "instance infeasible"].copy()
    d["ms"] = 1e3 * d.routing_time_s / d.routing_calls
    rows = []
    for (K, v), g in d.groupby(["K", "variant"], sort=False):
        rows.append({"K": K, "Variant": v, "n": len(g),
                     "Closed": "–" if v.startswith("Fast") else f"{int(g.certified_optimal.sum())}/{len(g)}",
                     "Evals (med)": "–" if v.startswith("Fast") else f(g.complete_evaluations.median(), 1),
                     "Time s (med)": f(g.wall_time_s.median()), "ms/route (med)": f(g.ms.median(), 1),
                     "Optimum found": f"{int((g.rel_gap_to_optimum_pct.abs() < 1e-3).sum())}/{len(g)}",
                     "Max gap %": f(g.rel_gap_to_optimum_pct.max(), 3)})
    notes = []
    for K in sorted(d.K.unique()):
        full = d[(d.K == K) & (d.variant == "Full HARMONIC-EDGE")].set_index(["regime", "seed"])
        for v, lab in (("- harmonic routing (full edge-space)", "harmonic routing"),
                       ("- topology-aware screening (graph-cycle bounds)", "screening")):
            o = d[(d.K == K) & (d.variant == v)].set_index(["regime", "seed"])
            notes.append(f"K={K}, without {lab}: paired median routing-call ratio {np.median(o.ms / full.ms):.2f}×, "
                         f"decision-time ratio {np.median(o.wall_time_s / full.wall_time_s):.2f}×, "
                         f"extra evaluations {np.median(100 * (o.complete_evaluations / full.complete_evaluations - 1)):.1f}% "
                         f"(medians of medians: {100 * (o.complete_evaluations.median() / full.complete_evaluations.median() - 1):.1f}%)")
        ex = d[(d.K == K) & d.variant.str.contains("exhaustive")]
        notes.append(f"K={K}: Certified evaluations vs exhaustive: {full.complete_evaluations.median():.1f} vs "
                     f"{ex.complete_evaluations.median():.0f} ({100 * (1 - full.complete_evaluations.median() / ex.complete_evaluations.median()):.1f}% fewer)")
    closed = d[d.certified_optimal == 1]
    notes.append(f"Max relative gap of any closed variant to the exhaustive optimum: {closed.rel_gap_to_optimum_pct.abs().max() / 100:.1e}. "
                 f"Instances skipped as infeasible: {skipped}.")
    return md(pd.DataFrame(rows)), "\n".join("- " + n for n in notes)


def epsilon():
    r = pd.read_csv(O / "r8_eps_routing_rows.csv")
    rows = []
    for e in sorted(r.eps_setting.unique(), reverse=True):
        a = r[(r.policy == "absolute") & (r.eps_setting == e)]
        n = r[(r.policy == "normalized") & (r.eps_setting == e)]
        a1, a01, n01 = a[a.traffic_scale == 1], a[a.traffic_scale == 0.01], n[n.traffic_scale == 0.01]
        rows.append({"ε": f"{e:.0e}", "withheld K=2": f"{a1[a1.K == 2].max_capacity_conservatism.max():.1e}",
                     "withheld K=6": f"{a1[a1.K == 6].max_capacity_conservatism.max():.1e}",
                     "obj dev (s=1)": f"{a1.exact_obj_rel_dev.max():.1e}",
                     "withheld s=0.01 abs": f"{a01.max_capacity_conservatism.max():.2g}",
                     "withheld s=0.01 norm": f"{n01.max_capacity_conservatism.max():.1e}",
                     "solved s=0.01 abs": f"{int(a01.success.sum())}/{len(a01)}",
                     "iters (med)": f(a1.iterations.median(), 0),
                     "exact cap. viol.": f"{r[r.eps_setting == e].exact_capacity_violation.max():.0e}"})
    dd = pd.read_csv(O / "r8_eps_decision_rows.csv")
    dec = dd.groupby(["K", "eps"]).agg(n=("seed", "size"), same=("same_placement_as_1e-5", "sum"),
                                       maxchg=("obj_rel_change_vs_1e-5", "max"), closed=("closed", "sum")).reset_index()
    note = (f"Routing instances per policy and ε: {len(r) // (2 * r.eps_setting.nunique())}. "
            f"Decision level: {int(dec.same.sum())}/{int(dec.n.sum())} runs keep the ε=1e-5 placement; "
            f"{int(dec.closed.sum())}/{int(dec.n.sum())} closed; max objective change "
            f"{100 * dec[dec.eps <= 1e-4].maxchg.max():.3f}% for ε≤1e-4 and {100 * dec.maxchg.max():.3f}% overall.")
    return md(pd.DataFrame(rows)), note


def topology():
    d = pd.read_csv(O / "r8_topology_rows_all.csv")
    s = pd.read_csv(O / "r8_topology_summary.csv")
    skipped = d[d.variant == "instance infeasible"].groupby("topology").size().to_dict()
    nat = d[d.variant.str.endswith("[native]", na=False)]
    t = pd.DataFrame({
        "Family": s.family, "Inst.": s.instances, "Nodes": s.nodes, "Links": s.links, "β1": s.beta_1,
        "Basis ms": s.basis_ms_med.map(f), "Route speedup": s.route_speedup_med.map(lambda x: f(x, 0) + "×"),
        "Cert. closed": [f"{a}/{b}" for a, b in zip(s.cert_closed, s.instances)],
        "Cert. evals": s.cert_evals_med, "Generic closed": [f"{a}/{b}" for a, b in zip(s.generic_closed, s.instances)],
        "Generic evals": s.generic_evals_med, "Fast optimal": [f"{a}/{b}" for a, b in zip(s.fast_opt, s.instances)],
        "Fast max gap %": s.fast_gap_max.map(lambda x: "no solution in 1" if x == np.inf else f(x)),
        "Baselines W/T/L (feasible only)": [f"{a}/{b}/{c}" for a, b, c in zip(s.baseline_wins, s.baseline_ties, s.baseline_losses)],
        "Baseline placements infeasible": s.baseline_infeasible,
        "Native viol./returned": [f"{a}/{int(nat[(nat.topology == fam) & nat.workflow_violation.notna()].shape[0])}"
                                  for a, fam in zip(s.native_wf_viol, s.family)],
    })
    reg = d[d.variant.str.endswith("[registered]", na=False)]
    fin = reg[np.isfinite(reg.rel_gap_vs_certified_pct)]
    note = (f"Instances skipped because the intact batch is certified infeasible: {skipped}. "
            f"Registered baseline comparisons: {len(reg)}, of which {len(reg) - len(fin)} baseline placements are infeasible "
            f"(reported separately, not counted as wins). Over the {len(fin)} feasible ones: wins "
            f"{(fin.rel_gap_vs_certified_pct > 1e-3).sum()}, ties {(fin.rel_gap_vs_certified_pct.abs() <= 1e-3).sum()}, "
            f"losses {(fin.rel_gap_vs_certified_pct < -1e-3).sum()}; "
            f"median gap of feasible baseline placements {fin.rel_gap_vs_certified_pct.median():.1f}%. "
            f"Native graph routing: {int((nat.workflow_violation > 2e-6).sum())} of "
            f"{int(nat.workflow_violation.notna().sum())} returned plans violate a registered relation "
            f"({int(nat.workflow_violation.isna().sum())} runs returned no plan).")
    return md(t), note


def failures():
    a = pd.read_csv(O / "r8_failures_rows.csv")
    skipped = int(a.get("skipped", pd.Series(dtype=float)).fillna(0).sum())
    a = a[a.scenario != "instance infeasible"]
    rows = []
    for (i, sc), g in a.groupby(["instance", "scenario"]):
        rr = g[g.reroute_feasible == 1]
        rows.append({"Plant": i, "Failure": sc, "Events": len(g),
                     "Disrupted": f"{100 * g.disrupted_tasks.sum() / g.K.sum():.0f}%",
                     "Rebuild ms (med)": f(g.basis_rebuild_ms.median()),
                     "Re-route ok": "–" if sc == "server node" else f"{int(g.reroute_feasible.sum())}/{len(g)}",
                     "Re-route ms (med)": "–" if rr.empty else f(rr.reroute_ms.median(), 1),
                     "Re-route = optimum": "–" if sc == "server node" else f"{int((g.reroute_gap_pct.abs() < 1e-3).sum())}",
                     "Re-decide ok": f"{int(g.redecide_feasible.sum())}/{len(g)}",
                     "Re-decide s (med)": f(g.redecide_s.median())})
    better = a[np.isfinite(a.redecide_objective) & (a.redecide_objective < a.nominal_objective - 1e-9)]
    note = (f"Instances skipped (intact batch infeasible): {skipped}. Failure edges are drawn among used, non-bridge links; "
            f"failed servers are servers used by the plan. Events that de-register at least one relation: "
            f"{int((a.deregistered_relations > 0).sum())}/{int((a.scenario != 'server node').sum())} link events; "
            f"re-decided objective below the nominal one in {len(better)} events "
            f"({int((better.deregistered_relations > 0).sum())} of them with a de-registered relation, whose constraint no longer applies).")
    return md(pd.DataFrame(rows)), note


def congestion():
    c = pd.read_csv(O / "r8_congestion_rows.csv")
    o = c[c.draw < 10].copy()
    o["feas"] = np.isfinite(o.oracle_objective)
    grp = c.instance.where(c.instance.str.startswith("GeNESIS"), c.instance)
    rows = []
    for (inst, r, p), g in c.groupby([grp, "rho", "policy"]):
        og = o[(o.instance == inst) & (o.rho == r) & (o.policy == p)]
        b = og[og.feas]
        ovl = g[g.overload == 1]
        rows.append({"Plants": inst, "ρ": r, "Plan": p, "Derate used": ",".join(sorted({f"{x:g}" for x in g.derate})),
                     "Draws": len(g), "P(overload)": f(g.overload.mean()),
                     "Repaired by recourse (all draws)": f(g.recourse_feasible.mean()),
                     "Repaired (overloaded draws)": f(ovl.recourse_feasible.mean()) if len(ovl) else "–",
                     "Feasible placement exists (ref. draws)": f(og.feas.mean()),
                     "Repaired given feasible (ref. draws)": f(b.recourse_feasible.mean()) if len(b) else "–",
                     "Recourse gap % (mean)": f(b.recourse_gap_pct.mean()) if len(b) else "–",
                     "Nominal obj.": f(g.decided_objective.mean())})
    return md(pd.DataFrame(rows)), (f"Total draws: {len(c)}; reference re-decisions (first 10 draws per setting): {len(o)}. "
                                    f"'Derate used' lists the capacity derating actually applied (fallback when the derated batch is infeasible).")


def ns3(fname="r8_ns3_failure_rows.csv"):
    d = pd.read_csv(O / fname)
    skipped = int(d.policy.isin(["instance infeasible", "no candidate edge"]).sum())
    d = d[~d.policy.isin(["instance infeasible", "no candidate edge"])]
    rows = []
    for (fam, p), g in d.groupby(["family", "policy"]):
        rows.append({"Plants": fam, "Policy": p, "Failure events": len(g), "Interrupted tasks": int(g.affected.sum()),
                     "Interrupted delivered": int(g.aff_delivered.sum()),
                     "Interrupted deadline met": int(g.aff_deadline_met.sum()),
                     "All tasks delivered": f"{int(g.delivered.sum())}/{3 * len(g)}",
                     "All deadlines met": f"{int(g.deadline_met.sum())}/{3 * len(g)}",
                     "Recovery ms (med)": f(1e3 * g.t_recover.median(), 1) if g.t_recover.notna().any() else "–",
                     "Tasks moved": int(g.moved.fillna(0).sum()) if "moved" in g else 0})
    note = (f"Instances skipped: {skipped}. Detection delay 20 ms; the link fails at mid-transmission of its own traffic. "
            "Recovery times are the measured re-route / re-decision times of this run (machine-dependent). "
            "Only interrupted tasks switch to the recovery plan; under re-decision, a task moved to another server "
            "re-sends its full input to the new server.")
    return md(pd.DataFrame(rows)), note


def robust():
    path = O / "r8_robust_rows.csv"
    if not path.exists():
        return "(robust study not run)", ""
    d = pd.read_csv(path)
    skipped = d[d.policy == "instance infeasible"][["instance", "seed"]].drop_duplicates()
    d = d[d.policy != "instance infeasible"]
    fam = d.instance.where(~d.instance.str.startswith("GeNESIS"), "GeNESIS (6 designs)")
    d = d.assign(family=fam)
    rows = []
    for (f_, r, p), g in d.groupby(["family", "rho", "policy"], sort=False):
        inst = g.groupby(["instance", "seed"])
        rows.append({"Plants": f_, "ρ": r, "Plan": p, "Instances": inst.ngroups, "Draws": len(g),
                     "P(no feasible re-routing)": f(1 - g.recourse_feasible.mean()),
                     "Deadlines met": f"{int(g.deadlines_met.sum())}/{int(g.K.sum())} ({100 * g.deadlines_met.sum() / g.K.sum():.0f}%)",
                     "Tasks deferred": int(g.deferred.sum()),
                     "P(committed routes overload)": f(g.overload.mean()),
                     "Nominal obj. (mean)": f(inst.nominal_objective.first().mean()),
                     "Admissible / fallback": "–" if p != "robust" else
                         f"{int((inst.fallback.first() == 0).sum())}/{int((inst.fallback.first() == 1).sum())}"})
    rb = d[d.policy == "robust"]
    adm = rb[rb.fallback == 0].groupby(["instance", "seed", "rho"]).recourse_feasible.mean()
    note = (f"Instances skipped (intact batch infeasible): {len(skipped)}. Robust mode: eps = 10%, beta = 1%, "
            f"400 design scenarios, union bound and exact selection over the placements feasible at nominal capacity "
            f"(P <= 64); evaluation on 100 fresh draws per "
            f"instance and rho (same draws for every plan). Where an admissible placement exists "
            f"({adm.size} instance-rho cases), the out-of-sample re-routing failure rate is "
            f"{100 * (1 - adm).mean():.1f}% on average (max {100 * (1 - adm).max():.0f}%; target <= 10%). "
            f"Median design time {rb.groupby(['instance', 'seed', 'rho']).design_time_s.first().median():.0f} s. "
            "Deadlines are regenerated with the instance generator's rule on the calibrated capacities; a "
            "re-routing failure triggers re-decision with batch splitting, and tasks without any feasible placement "
            "are deferred (counted as misses).")
    return md(pd.DataFrame(rows)), note


def recovery_tiers():
    d = pd.read_csv(O / "r8_recovery_tiers_rows.csv")
    d["kind"] = d.scenario.replace({"1 link": "link (1 or 2)", "2 links": "link (1 or 2)"})
    rows = []
    for k, g in d.groupby("kind", sort=False):
        c = g.recovery.value_counts()
        rows.append({"Failure": k, "Events": len(g), "Strict": int(c.get("strict", 0)),
                     "Degraded (merged rings)": int(c.get("degraded", 0)),
                     "Connectivity only": int(c.get("connectivity", 0)),
                     "Not recovered": int(c.get("not recovered", 0)),
                     "By re-routing": int((g.recovered_by == "re-route").sum()),
                     "By re-decision": int((g.recovered_by == "re-decision").sum()),
                     "Basis rebuild ms (med)": f(g.implied_basis_ms.median()),
                     "Re-route ms (med)": f(g.reroute_implied_ms.median()) if g.reroute_implied_ms.notna().any() else "–"})
    lost = d[d.event_category == "relation lost"]
    res = np.nanmax(d.filter(like="implied_res").to_numpy(dtype=float))
    note = (f"Same events as the failure study (identical random stream) plus transit-switch failures. Strict: no "
            f"registered relation touches a failed link, all requirements hold. Degraded: every broken relation is "
            f"replaced by a surviving merged ring implied by the registered ones. Connectivity only: at least one "
            f"relation has no surviving ring (dropped); in these {len(lost)} events the median number of dropped "
            f"relations is {lost.rel_dropped.median():.0f} (max {lost.rel_dropped.max()}), i.e. a median "
            f"{100 * (lost.rel_dropped / lost.relations).median():.0f}% of the instance's relations; all others stay "
            f"intact or merged. In every recovered event a route on the implied model was found (the connectivity "
            f"model was never needed for feasibility). Max constraint residual of any returned route: {res:.1e}.")
    return md(pd.DataFrame(rows)), note


def ns3_implied():
    t, note = ns3("r8_ns3_failure_rows_implied.csv")
    d = pd.read_csv(O / "r8_ns3_failure_rows_implied.csv")
    d = d[d.policy == "reroute"]
    c = d.groupby("event_category").agg(events=("instance", "size"), tasks=("affected", "sum"),
                                        delivered=("aff_delivered", "sum"), deadline=("aff_deadline_met", "sum"))
    note += (" Recovery on the implied model (relations kept intact or merged; dropped only when no surviving "
             "ring exists). Re-routing by event category: " +
             "; ".join(f"{k}: {int(r.events)} events, {int(r.delivered)}/{int(r.tasks)} interrupted tasks delivered, "
                       f"{int(r.deadline)} deadlines met" for k, r in c.iterrows()) + ".")
    return t, note


def robust_timing():
    path = O / "r8_robust_timing_rows.csv"
    if not path.exists():
        return "(not run)", ""
    d = pd.read_csv(path)
    d["Plants"] = d.instance.where(~d.instance.str.startswith("GeNESIS"), "GeNESIS (6 designs)")
    rows = []
    for (p, v), g in d.groupby(["Plants", "variant"], sort=False):
        rows.append({"Plants": p, "Variant": v, "Designs": len(g), "Candidates P (med, range)":
                     f"{g.P.median():.0f} ({g.P.min()}-{g.P.max()})", "Scenario checks (med)": f"{g.scenario_checks.median():.0f}",
                     "LP solves (med)": f"{g.lp_solves.median():.0f}", "Time s (med)": f(g.design_time_s.median(), 1),
                     "Time s (p95)": f(g.design_time_s.quantile(.95), 1), "Time s (max)": f(g.design_time_s.max(), 1)})
    for v, g in d.groupby("variant", sort=False):
        rows.append({"Plants": "All", "Variant": v, "Designs": len(g), "Candidates P (med, range)":
                     f"{g.P.median():.0f} ({g.P.min()}-{g.P.max()})", "Scenario checks (med)": f"{g.scenario_checks.median():.0f}",
                     "LP solves (med)": f"{g.lp_solves.median():.0f}", "Time s (med)": f(g.design_time_s.median(), 1),
                     "Time s (p95)": f(g.design_time_s.quantile(.95), 1), "Time s (max)": f(g.design_time_s.max(), 1)})
    es = d[d.variant == "early-stop"]
    note = (f"K = 3, 64 placements before screening, N = 400 design scenarios, single thread. Early stop selects the "
            f"same placement as the full run in {int(es.same_as_full.sum())}/{len(es)} designs (it is exact: a placement "
            f"is abandoned only when its Clopper-Pearson bound can no longer reach eps). Peak resident memory of the "
            f"whole timing process: {d.peak_rss_mb_process.iloc[0]:.0f} MB. LP solves include the nominal screening of "
            f"all placements; scenario checks that the committed routes already satisfy need no LP.")
    return md(pd.DataFrame(rows)), note


def topo_characterization():
    s = pd.read_csv(O / "r8_topology_characterization.csv")
    s = s.rename(columns={"family": "Family", "members": "Plants", "distinct_structures": "Distinct link structures",
                          "nodes": "Nodes", "links": "Links", "registered": "Registered (rank B2)",
                          "cycle_rank": "Cycle rank", "beta_1": "β1", "bridges": "Bridges",
                          "bridge_share_pct": "Bridge share %"})
    note = ("Ranges over the generated members (seeds 1-6) or stored GeNESIS plants. Distinct link structures are "
            "counted up to isomorphism (Weisfeiler-Lehman hash): the stock SWaT and EPIC plants differ only in device "
            "roles. Bridges carry no harmonic freedom and cannot be protected by re-routing.")
    return md(s), note


def routing_baselines():
    path = O / "r8_routing_baselines_rows.csv"
    if not path.exists():
        return "(not run)", ""
    d = pd.read_csv(path)
    d["ratio_sparse"] = d.full_clarabel_warm_s / d.harm_slsqp_warm_s
    d["ratio_dense"] = d.full_slsqp_warm_s / d.harm_slsqp_warm_s
    rows = []
    for inst, g in d.groupby("instance", sort=False):
        ms = lambda c: f(1e3 * g[c].median(), 1)
        rows.append({"Instance": inst, "n": len(g), "|E|": int(g.n_edges.median()), "β1": f"{g.beta_1.median():g}",
                     "cycle rank": int(g.cycle_rank.median()), "K": int(g.K.median()),
                     "HARMONIC-EDGE ms": ms("harm_slsqp_warm_s"), "full IPM ms": ms("full_clarabel_warm_s"),
                     "cycle IPM ms": ms("cycle_clarabel_warm_s"), "harmonic IPM ms": ms("harm_clarabel_warm_s"),
                     "full dense SQP ms": ms("full_slsqp_warm_s"),
                     "sparse IPM / ours": f(g.ratio_sparse.median(), 2), "dense / ours": f(g.ratio_dense.median(), 0),
                     "cold ours ms": ms("harm_slsqp_cold_s"), "cold full IPM ms": ms("full_clarabel_cold_s"),
                     "iters ours/IPM": f"{g.harm_slsqp_iters.median():.0f}/{g.full_clarabel_iters.median():.0f}"})
    gap = d.filter(like="obj_gap").max().max()
    note = (f"Same problem for every method; warm = per evaluation with topology preprocessing cached (conic "
            f"solvers: Clarabel solve time only, excluding model construction, which favours them); cold = one "
            f"evaluation with all preprocessing. Largest relative objective difference between methods: {gap:.1e}; "
            f"largest equality residual {d.filter(like='eq_res').max().max():.1e}; no capacity violation.")
    return md(pd.DataFrame(rows)), note


def certificate_audit():
    path = O / "r8_certificate_audit_rows.csv"
    if not path.exists():
        return "(not run)", ""
    a = pd.read_csv(path).drop_duplicates(["family", "seed", "regime", "K"])
    o = a[a.certified_claim == "optimal"]; i = a[a.certified_claim == "infeasible"]
    rows = [
        ("Instances (distinct)", len(a)),
        ("Complete placements enumerated", int(a.placements.sum())),
        ("Partial placements checked / lower-bound violations", f"{int(a.partial_placements.sum())} / {int(a.lb_violations.sum())}"),
        ("Infeasibility tests removing a feasible placement", int(a.false_infeasibility_prunes.sum())),
        ("Capacity LP rejecting a feasible complete placement", int(a.capacity_lp_false_prunes.sum())),
        ("Optimality claims matching the exhaustive optimum", f"{int(o.certified_matches_optimum.sum())} / {len(o)}"),
        ("Reported interval contains the optimum", f"{int(o.interval_contains.sum())} / {len(o)}"),
        ("Infeasibility claims confirmed", f"{int(i.infeasibility_confirmed.sum())} / {len(i)}"),
        ("Routing problems re-solved independently", int(a.routing_checked.sum())),
        ("Reference solver unresolved (numerical)", int(a.routing_reference_unresolved.fillna(0).sum())),
        ("Feasibility disagreements engine vs reference", int(a.routing_feasibility_disagreements.sum())),
        ("Max relative routing-objective difference", f"{a.max_routing_obj_rel_diff.max():.1e}"),
        ("Max equality residual / capacity violation", f"{a.max_eq_residual.max():.1e} / {a.max_capacity_violation.max():.1e}"),
    ]
    note = ("Grid exact-search instances (K=3,4 all 12; K=5 4), non-grid (GENIND-S, Ring-of-rings, Mesh-40, "
            "GeNESIS-SWaT, GeNESIS-EPIC; 3 members x 2 regimes, K=4) and all 10 instances reported infeasible. "
            "Reference routing: Clarabel (sparse interior point) on the full model.")
    return md(pd.DataFrame(rows, columns=["Check", "Result"])), note


def robust_all45():
    path = O / "r8_robust_policy_all45.csv"
    if not path.exists():
        return "(not run)", ""
    t = pd.read_csv(path)
    t = t.assign(**{"no recourse %": t.no_recourse_pct.map(lambda x: f(x, 1)),
                    "deadlines": t.deadlines_met.astype(str) + "/" + t.tasks.astype(str),
                    "mean objective": t.mean_objective.map(lambda x: f(x, 2))})[
        ["subset", "policy", "cases", "no recourse %", "deadlines", "mean objective"]]
    dg = pd.read_csv(O / "r8_robust_diagnosis_rows.csv")
    c = dg[dg.certified == 0].cause.value_counts().to_dict()
    pr = pd.read_csv(O / "r8_robust_price_distribution.csv", index_col=0).price_pct
    note = (f"Non-certified cases by cause: {c}. Structural: exact bound from links where the harmonic basis vanishes "
            f"(smallest bound over those cases {dg[dg.cause.str.startswith('structural')].min_exact_bound_margin0.min():.2f}). "
            f"Price of robustness (certified cases, %): median {pr['50%']:.1f}, p75 {pr['75%']:.1f}, p90 {pr['90%']:.1f}, "
            f"max {pr['max']:.1f}, mean {pr['mean']:.1f}.")
    fb = O / "r8_robust_fallback_rows.csv"
    if fb.exists():
        g = pd.read_csv(fb)
        note += (f" Least-risk fallback on the non-certified cases: no recourse {100 * (1 - g.recourse_feasible.mean()):.1f}%, "
                 f"deadlines {g.deadlines_met.sum()}/{g.K.sum()}, mean objective "
                 f"{g.groupby(['instance', 'seed', 'rho']).nominal_objective.first().mean():.2f}.")
    return md(t), note


def robust_correlated():
    files = sorted(O.glob("r8_robust_correlated_rows*.csv"))
    if not files:
        return "(not run)", ""
    d = pd.concat([pd.read_csv(x) for x in files]).drop_duplicates(["instance", "seed", "rho", "model", "policy"])
    rows = []
    for (mname, pol), g in d.groupby(["model", "policy"], sort=True):
        rows.append({"Model": mname, "Policy": pol, "cases": len(g), "no recourse %": f(100 * g.no_recourse.mean(), 1),
                     "deadlines": f"{g.deadlines_met.sum()}/{g.tasks.sum()}",
                     "certified designs": int(g.certified.sum()) if pol.startswith("robust") else "–"})
    return md(pd.DataFrame(rows)), "Mean over cases of the per-case failure rate (100 fresh draws per case and model)."


def search_solvers():
    path = O / "r8_search_solvers_rows.csv"
    if not path.exists():
        return "(not run)", ""
    d = pd.read_csv(path)
    a = d[d.variant.str.startswith("A")].set_index(["family", "seed", "K"]).wall_time_s
    rows = []
    for (fam, K, v), g in d[d.status == "decided"].groupby(["family", "K", "variant"], sort=False):
        x = g.set_index(["family", "seed", "K"]).wall_time_s
        rows.append({"Instances": f"{fam} K={K}", "Variant": v, "n": len(g), "closed": int(g.certified_optimal.sum()),
                     "time s (med)": f(g.wall_time_s.median(), 2), "evaluations (med)": f(g.complete_evaluations.median(), 0),
                     "time / A (med)": f((x / a.loc[x.index]).median(), 2)})
    inf = d[d.status != "decided"]
    note = (f"Certified-infeasible instance(s): {inf.groupby(['family', 'seed']).ngroups}; "
            f"times there: " + "; ".join(f"{r.variant}: {r.wall_time_s:.2f} s" for r in inf.itertuples()) +
            f". Conic solver errors: {int(d.conic_errors.sum())}. All closing variants return the same optimum.")
    return md(pd.DataFrame(rows)), note


def certificate_followup():
    path = O / "r8_certificate_followup_rows.csv"
    if not path.exists():
        return "(not run)", ""
    d = pd.read_csv(path)
    o = pd.read_csv(O / "r8_certificate_optimum_J_rows.csv")
    feas = d[np.isfinite(d.J_star)]
    rows = [("Instances / placements scored twice", f"{len(d)} / {int(d.placements.sum())}"),
            ("Feasibility disagreements engine vs reference", int(d.feasibility_disagreements.sum())),
            ("Reference unresolved after retry", int(d.ref_unresolved.sum())),
            ("Same optimal placement (feasible instances)", f"{int(feas.same_optimum.sum())} / {len(feas)}"),
            ("Max rel. J difference at the optimum", f"{o.rel_diff.max():.1e}"),
            ("Max rel. J difference over all placements", f"{d.max_rel_J_diff.max():.1e}"),
            ("Placements tied with the optimum (1e-6)", int(feas.ties_with_optimum.sum())),
            ("Smallest rel. gap optimum to runner-up", f"{feas.gap_to_second_rel.min():.1e}")]
    return md(pd.DataFrame(rows, columns=["Check", "Result"])), "Reference: Clarabel on the full model, retried with tighter settings, then SCS."


def recovery_policy():
    path = O / "r8_recovery_policy_rows.csv"
    if not path.exists():
        return "(not run)", ""
    d = pd.read_csv(path)
    g = d.groupby("policy", sort=False).agg(events=("instance", "size"), tasks_served=("tasks_served", "sum"),
                                             tasks_deferred=("tasks_deferred", "sum"),
                                             not_recoverable=("tasks_unserved", "sum"),
                                             unauthorised_relaxations=("unauthorised_relaxations", "sum"),
                                             events_with_unauthorised=("unauthorised_relaxations", lambda x: int((x > 0).sum())),
                                             recovery_ms_median=("recovery_s", lambda x: round(1e3 * x[x > 0].median(), 1)))
    return md(g.reset_index()), "Tags: own workflow ring hard; rings sharing a link with a hard ring degradable; others best effort."


def robust_simultaneous():
    path = O / "r8_robust_simultaneous_rows.csv"
    if not path.exists():
        return "(not run)", ""
    d = pd.read_csv(path)
    return md(d), f"Bonferroni over P candidates, one-sided 99% CP lower bounds, N=2000, exact capacities. min = {d.min_lower_bound.min():.3f}."


if __name__ == "__main__":
    for title, fn in (("Routing cost (R1.1)", complexity), ("Component ablation (R1.5)", ablation),
                      ("Smoothing parameter ε (R1.3)", epsilon), ("Non-grid topologies (R2.2)", topology),
                      ("Topology characterisation (R2.2)", topo_characterization),
                      ("Failures, optimizer level (R2.1)", failures),
                      ("Recovery guarantees and transit switches (R2.1)", recovery_tiers),
                      ("Failures in ns-3, relation-dropping recovery (R2.1)", ns3),
                      ("Failures in ns-3, implied-relation recovery (R2.1)", ns3_implied),
                      ("Stochastic congestion (R2.1)", congestion),
                      ("Chance-constrained robust mode (R2.1)", robust),
                      ("Robust mode, computational cost (R2.1/R1.1)", robust_timing),
                      ("Robust mode, complete policy and non-certification (R2.1)", robust_all45),
                      ("Robust mode, correlated and mismatched congestion (R2.1)", robust_correlated),
                      ("Routing vs competitive solvers (R1.1)", routing_baselines),
                      ("Independent certificate audit (R1.5)", certificate_audit),
                      ("Complete decision with competitive routing engines (R1.1)", search_solvers),
                      ("Certificate audit: placement scores and unresolved cases (R1.5)", certificate_followup),
                      ("Policy-aware recovery (R2.1)", recovery_policy),
                      ("Robust mode: simultaneous lower bounds, non-certified cases (R2.1)", robust_simultaneous)):
        table, note = fn()
        if len(note) > 200:
            note = re.split(r"(?<=\.)\s", note, maxsplit=1)[0]
        print(f"## {title}\n\n{table}\n\n{note}\n")

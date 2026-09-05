from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from harmonic_coop.cell_complex import CellComplex
from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine, InfeasibleBatchError
from harmonic_coop.final_policy import r5a8_final_policy_kwargs, r6_certified_policy_kwargs
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.scenario import Plant, Task
from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance, make_engine
from r6_m2_certified_search_audit import exact_evaluate
from harmonic_coop.registered_environment import require_registered_environment


STANDARD_VARIANTS = {
    "HARMONIC-COOP": {},
    "Graph-relaxed B&B": {
        "certified_bound_model": "graph",
        "certified_use_invariant_certificate": False,
    },
    "Zero-bound B&B": {
        "certified_bound_model": "zero",
        "certified_use_invariant_certificate": False,
        "certified_branching_rule": "fixed",
        "certified_use_greedy_warm_start": False,
    },
    "No invariant certificate": {
        "certified_use_invariant_certificate": False,
    },
    "No queue LP": {
        "certified_use_queue_lp": False,
    },
    "Fixed-order branching": {
        "certified_branching_rule": "fixed",
    },
    "No greedy incumbent": {
        "certified_use_greedy_warm_start": False,
    },
}


def r6_engine(plant, kwargs, link_state, server_state, *, solver_mode="harmonic", overrides=None, time_budget=None):
    kw = dict(kwargs)
    kw.update(r6_certified_policy_kwargs("harmonic" if solver_mode == "harmonic" else "particular", time_budget_s=time_budget))
    kw["solver_mode"] = solver_mode
    kw["routing_window"] = kwargs["routing_window"]
    kw["precomputed_harmonic"] = kwargs["precomputed_harmonic"]
    kw["backlog_cost"] = kwargs["backlog_cost"]
    if overrides:
        kw.update(overrides)
    return make_engine(plant, kw, link_state, server_state, candidate_pool=None)


def r5_engine(plant, kwargs, link_state, server_state):
    kw = dict(kwargs)
    kw.update(r5a8_final_policy_kwargs("harmonic"))
    kw["solver_mode"] = "harmonic"
    kw["routing_window"] = kwargs["routing_window"]
    kw["precomputed_harmonic"] = kwargs["precomputed_harmonic"]
    kw["backlog_cost"] = kwargs["backlog_cost"]
    kw["max_exhaustive_placements"] = max(kw.get("max_exhaustive_placements", 2000), 50000)
    return make_engine(plant, kw, link_state, server_state, candidate_pool=None)


def exhaustive_oracle(plant, tasks, kwargs, link_state, server_state):
    engine = r6_engine(plant, kwargs, link_state, server_state)
    tasks = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    decision_time = max(t.arrival for t in tasks)
    cache = engine._build_certified_pair_cache(tasks, decision_time)
    best = None
    best_place = None
    feasible = 0
    t0 = perf_counter()
    for placement in itertools.product(*cache.candidate_lists):
        placement = tuple(int(x) for x in placement)
        ev = exact_evaluate(engine, tasks, placement, decision_time)
        if not ev.feasible:
            continue
        feasible += 1
        if best is None or ev.objective < best.objective - 1e-8 or (
            abs(ev.objective - best.objective) <= 1e-8 and placement < best_place
        ):
            best = ev
            best_place = placement
    elapsed = perf_counter() - t0
    if best is None:
        raise RuntimeError("oracle found no feasible placement")
    return {
        "placement": best_place,
        "objective": float(best.objective),
        "feasible_placements": feasible,
        "total_placements": int(np.prod([len(x) for x in cache.candidate_lists])),
        "time_s": elapsed,
    }



def canonical_reevaluation(plant, kwargs, link_state, server_state,
                           tasks, batch, oracle):
    """Re-score a heuristically selected placement under the canonical response.

    Returns objective/feasibility/gap only; selection metadata (shortlist size,
    decision time, certificate status) is preserved by the caller.
    """
    engine = r6_engine(plant, kwargs, link_state, server_state)
    ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    decision_time = max(t.arrival for t in ordered)
    placement = tuple(int(x) for x in batch.placement)
    ev = exact_evaluate(engine, ordered, placement, decision_time)
    if not ev.feasible:
        return {"objective": float("inf"), "relative_objective_gap": float("inf"),
                "canonical_reevaluated": True}
    gap = (float(ev.objective) - oracle["objective"]) / max(abs(oracle["objective"]), 1e-12)
    return {
        "objective": float(ev.objective),
        "capacity_violation": float(getattr(ev, "capacity_violation", 0.0) or 0.0),
        "equality_violation": float(getattr(ev, "equality_violation", 0.0) or 0.0),
        "relative_objective_gap": gap,
        "canonical_reevaluated": True,
    }


def batch_row(batch, *, family, variant, regime, seed, oracle=None, K=None, n_servers=None):
    row = {
        "family": family,
        "variant": variant,
        "regime": regime,
        "seed": seed,
        "K": len(batch.task_ids) if K is None else K,
        "n_servers": n_servers,
        "placement": ";".join(map(str, batch.placement)),
        "objective": float(batch.objective),
        "decision_time_s": float(batch.decision_time_s),
        "n_routing_solves": int(batch.n_routing_solves),
        "complete_evaluations": int(batch.certified_complete_evaluations),
        "expanded_nodes": int(batch.certified_expanded_nodes),
        "generated_nodes": int(batch.certified_generated_nodes),
        "pruned_by_bound": int(batch.certified_pruned_by_bound),
        "pruned_by_queue": int(batch.certified_pruned_by_queue),
        "pruned_by_invariant": int(batch.certified_pruned_by_invariant),
        "pruned_by_capacity_lp": int(batch.certified_pruned_by_capacity_lp),
        "max_open_nodes": int(batch.certified_max_open_nodes),
        "certified_gap": float(batch.certified_relative_gap),
        "certified_optimal": int(batch.certified_optimal),
        "certified_timed_out": int(batch.certified_timed_out),
        "capacity_violation": float(batch.capacity_violation),
        "equality_violation": float(batch.equality_violation),
    }
    if oracle is not None:
        row.update({
            "oracle_objective": oracle["objective"],
            "oracle_placement": ";".join(map(str, oracle["placement"])),
            "total_placements": oracle["total_placements"],
            "oracle_time_s": oracle["time_s"],
            "placement_hit": int(tuple(batch.placement) == tuple(oracle["placement"])),
            "relative_objective_gap": (float(batch.objective) - oracle["objective"]) / max(abs(oracle["objective"]), 1e-12),
            "evaluation_reduction_pct": 100.0 * (1.0 - int(batch.certified_complete_evaluations) / oracle["total_placements"]),
        })
    return row


def run_standard(output: Path, seed_start: int, n_seeds: int):
    rows = []
    spec = AuditSpec()
    for regime in REGIMES:
        for seed in range(seed_start, seed_start + n_seeds):
            print(f"standard {regime} {seed}: build", flush=True)
            plant, tasks, kwargs, ls, ss = build_instance(spec, seed, regime)
            oracle = exhaustive_oracle(plant, tasks, kwargs, ls, ss)
            print(f"standard {regime} {seed}: oracle done", flush=True)
            for variant, overrides in STANDARD_VARIANTS.items():
                print(f"  variant {variant}", flush=True)
                engine = r6_engine(plant, kwargs, ls, ss, overrides=overrides)
                batch = engine.decide_batch(tasks)
                _row = batch_row(batch, family="standard", variant=variant, regime=regime, seed=seed, oracle=oracle, K=spec.K, n_servers=spec.n_servers)
                _row["selection_complete_evaluations"] = _row["complete_evaluations"]
                _row["complete_evaluations_incl_scoring"] = _row["complete_evaluations"]
                _row["evaluation_reduction_pct_incl_scoring"] = _row.get("evaluation_reduction_pct")
                _row["canonical_reevaluated"] = False
                rows.append(_row)

            try:
                batch = r5_engine(plant, kwargs, ls, ss).decide_batch(tasks)
                row = batch_row(batch, family="standard", variant="R5 top-three", regime=regime, seed=seed, oracle=oracle, K=spec.K, n_servers=spec.n_servers)




                row.update(canonical_reevaluation(plant, kwargs, ls, ss, tasks, batch, oracle))
                _sel = int(getattr(batch, "screen_shortlist_size", row.get("complete_evaluations", 0)))
                _tot = int(oracle["total_placements"])
                row["complete_evaluations"] = _sel
                row["selection_complete_evaluations"] = _sel
                row["complete_evaluations_incl_scoring"] = _sel + 1
                row["evaluation_reduction_pct"] = 100.0 * (1.0 - _sel / _tot)
                row["evaluation_reduction_pct_incl_scoring"] = 100.0 * (1.0 - (_sel + 1) / _tot)
                row["complete_evaluations"] = int(batch.screen_shortlist_size)
                row["evaluation_reduction_pct"] = 100.0 * (1.0 - batch.screen_shortlist_size / oracle["total_placements"])
                rows.append(row)
            except InfeasibleBatchError:
                pass

            try:
                batch = r6_engine(plant, kwargs, ls, ss, solver_mode="particular").decide_batch(tasks)
                rows.append(batch_row(batch, family="standard", variant="Particular-flow certified", regime=regime, seed=seed, oracle=oracle, K=spec.K, n_servers=spec.n_servers))
            except InfeasibleBatchError:
                rows.append({"family":"standard","variant":"Particular-flow certified","regime":regime,"seed":seed,"K":spec.K,"n_servers":spec.n_servers,"infeasible":1})
    df = pd.DataFrame(rows)
    df.to_csv(output / "r6_m3_standard_rows.csv", index=False)
    return df


def build_queue_stress(seed: int):
    spec = AuditSpec(K=4, n_servers=4)
    plant, tasks, kwargs, ls, ss = build_instance(spec, seed, "nominal")
    plant.link_capacity *= 4.0
    plant.server_capacity[:] = 100.0
    for server, cap in zip(plant.servers, [7.5, 7.5, 4.5, 4.5]):
        plant.server_capacity[server] = cap
    targets = [7.0, 7.0, 4.0, 4.0]
    adjusted = []
    for task, target in zip(tasks, targets):
        load = np.asarray(task.stage_load, float)
        load = load * (target / max(load.sum(), 1e-12))
        adjusted.append(Task(task.task_id, task.workflow_id, task.arrival, task.arrival + 25.0, load, np.asarray(task.data_size, float) * 0.45, task.origin))
    return plant, adjusted, kwargs, ls, ss, spec


def build_bridge_stress(seed: int):


    edges = [
        (0, 1), (1, 2), (2, 3), (0, 3),
        (1, 4), (4, 5), (2, 5),
        (0, 6), (3, 7), (4, 8), (5, 9),
    ]
    faces = [(0, 1, 2, 3)]
    cx = CellComplex(10, edges, faces)
    cx.check_chain_complex()
    Hs = harmonic_basis(cx)
    if Hs.beta_1 != 1:
        raise AssertionError(Hs.beta_1)
    rng = np.random.default_rng(70000 + seed)
    servers = [6, 7, 8, 9]
    gateways = [0, 1, 2, 3, 4, 5]
    speed = np.full(10, 0.4)
    speed[servers] = rng.uniform(1.0, 1.6, len(servers))
    server_cap = np.full(10, 100.0)
    server_cap[servers] = 30.0
    link_cap = np.full(cx.n_edges, 8.0)
    branch_edges = [cx.edge_id(0, 6), cx.edge_id(3, 7), cx.edge_id(4, 8), cx.edge_id(5, 9)]
    routing_window = 1.0
    link_cap[branch_edges] = 1.15 / routing_window
    plant = Plant(cx, speed, server_cap, link_cap, faces, gateways, servers)
    tasks = []
    for k, origin in enumerate([1, 2, 4]):
        arrival = 0.02 * k
        tasks.append(Task(k, 0, arrival, arrival + 20.0, np.asarray([1.0, 1.0, 1.0, 1.0]), np.asarray([1.0, 0.7, 0.5, 0.3]), origin))
    kwargs = dict(
        batch_size=3,
        routing_window=routing_window,
        candidate_pool=None,
        max_coordinate_passes=3,
        pairwise_refinement=False,
        deadline_penalty=8.0,
        weight_network=0.25,
        weight_energy=0.02,
        backlog_cost=1.0,
        congestion_weight=1.0,
        control_fraction=0.15,
        search_solver_tol=1e-7,
        final_solver_tol=1e-7,
        precomputed_harmonic=Hs,
    )
    return plant, tasks, kwargs, np.zeros(cx.n_edges), np.zeros(10), branch_edges


def run_certificate_stress(output: Path, seed_start: int, n_seeds: int):
    rows = []
    for seed in range(seed_start, seed_start + n_seeds):
        plant, tasks, kwargs, ls, ss, spec = build_queue_stress(seed)
        for name, overrides in {
            "Queue LP on": {"certified_use_queue_lp": True},
            "Queue LP off": {"certified_use_queue_lp": False},
        }.items():
            batch = r6_engine(plant, kwargs, ls, ss, overrides=overrides).decide_batch(tasks)
            rows.append(batch_row(batch, family="queue_stress", variant=name, regime="queue_hall", seed=seed, K=spec.K, n_servers=spec.n_servers))

    for seed in range(seed_start, seed_start + n_seeds):
        plant, tasks, kwargs, ls, ss, branch_edges = build_bridge_stress(seed)
        for name, use_inv in {"Invariant certificate on":True, "Invariant certificate off":False}.items():
            overrides = {
                "certified_bound_model":"zero",
                "certified_use_invariant_certificate":use_inv,
                "certified_use_queue_lp":False,
                "certified_use_greedy_warm_start":False,
                "certified_branching_rule":"fixed",
            }
            batch = r6_engine(plant, kwargs, ls, ss, overrides=overrides).decide_batch(tasks)
            row = batch_row(batch, family="invariant_stress", variant=name, regime="bridge_capacity", seed=seed, K=3, n_servers=4)
            row["n_invariant_edges"] = len(branch_edges)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(output / "r6_m3_certificate_stress_rows.csv", index=False)
    return df


def run_scaling(output: Path, seed_start: int, n_seeds: int):
    rows = []
    for K in [3, 4]:
        spec = AuditSpec(K=K, n_servers=5)
        for seed in range(seed_start, seed_start + n_seeds):
            plant, tasks, kwargs, ls, ss = build_instance(spec, seed, "tight")
            oracle = exhaustive_oracle(plant, tasks, kwargs, ls, ss)
            for variant, overrides in {
                "HARMONIC-COOP":{},
                "Graph-relaxed B&B":{"certified_bound_model":"graph", "certified_use_invariant_certificate":False},
                "Zero-bound B&B":{"certified_bound_model":"zero", "certified_use_invariant_certificate":False, "certified_branching_rule":"fixed", "certified_use_greedy_warm_start":False},
            }.items():
                batch = r6_engine(plant, kwargs, ls, ss, overrides=overrides).decide_batch(tasks)
                rows.append(batch_row(batch, family="scaling", variant=variant, regime="tight", seed=seed, oracle=oracle, K=K, n_servers=spec.n_servers))
    df = pd.DataFrame(rows)
    df.to_csv(output / "r6_m3_scaling_rows.csv", index=False)
    return df


def run_anytime(output: Path, seed: int):
    spec = AuditSpec(K=4, n_servers=4)
    plant, tasks, kwargs, ls, ss = build_instance(spec, seed, "very_tight_loaded")
    rows = []

    exact = r6_engine(plant, kwargs, ls, ss).decide_batch(tasks)
    for budget in [1e-6, 1e-4, 5e-4, 1e-3, 5e-3, 2e-2, 1e-1]:
        batch = r6_engine(plant, kwargs, ls, ss, time_budget=budget).decide_batch(tasks)
        rows.append({
            "budget_s":budget,
            "decision_time_s":batch.decision_time_s,
            "objective":batch.objective,
            "exact_objective":exact.objective,
            "realised_relative_gap":(batch.objective-exact.objective)/max(abs(exact.objective),1e-12),
            "certified_relative_gap":batch.certified_relative_gap,
            "lower_bound":batch.certified_lower_bound,
            "upper_bound":batch.certified_upper_bound,
            "certificate_contains_optimum":int(batch.certified_lower_bound <= exact.objective + 2e-6 <= batch.certified_upper_bound + 2e-6),
            "expanded_nodes":batch.certified_expanded_nodes,
            "complete_evaluations":batch.certified_complete_evaluations,
            "timed_out":int(batch.certified_timed_out),
        })
    rows.append({
        "budget_s":np.inf,
        "decision_time_s":exact.decision_time_s,
        "objective":exact.objective,
        "exact_objective":exact.objective,
        "realised_relative_gap":0.0,
        "certified_relative_gap":0.0,
        "lower_bound":exact.certified_lower_bound,
        "upper_bound":exact.certified_upper_bound,
        "certificate_contains_optimum":1,
        "expanded_nodes":exact.certified_expanded_nodes,
        "complete_evaluations":exact.certified_complete_evaluations,
        "timed_out":0,
    })
    df = pd.DataFrame(rows)
    df.to_csv(output / "r6_m3_anytime_rows.csv", index=False)
    return df


def summarise(output: Path, standard, stress, scaling, anytime):
    proposed = standard[standard.variant == "HARMONIC-COOP"]
    by_variant = {}
    for variant, g in standard.groupby("variant"):
        valid = g.dropna(subset=["objective"])
        by_variant[variant] = {
            "instances": int(len(valid)),
            "placement_hit_rate": float(valid.get("placement_hit", pd.Series(dtype=float)).mean()) if "placement_hit" in valid else None,
            "mean_relative_objective_gap_pct": float(100*valid.get("relative_objective_gap", pd.Series([np.nan])).mean()),
            "mean_complete_evaluations": float(valid.get("complete_evaluations", pd.Series([np.nan])).mean()),
            "mean_expanded_nodes": float(valid.get("expanded_nodes", pd.Series([np.nan])).mean()),
            "mean_decision_time_ms": float(1000*valid.decision_time_s.mean()),
        }
    stress_summary = {}
    for family, gg in stress.groupby("family"):
        stress_summary[family] = {}
        for variant, g in gg.groupby("variant"):
            stress_summary[family][variant] = {
                "mean_expanded_nodes":float(g.expanded_nodes.mean()),
                "mean_generated_nodes":float(g.generated_nodes.mean()),
                "mean_complete_evaluations":float(g.complete_evaluations.mean()),
                "mean_pruned_by_queue":float(g.pruned_by_queue.mean()),
                "mean_pruned_by_invariant":float(g.pruned_by_invariant.mean()),
            }
    scale_summary = {}
    for (K, variant), g in scaling.groupby(["K","variant"]):
        scale_summary[f"K{int(K)}|{variant}"] = {
            "mean_time_ms":float(1000*g.decision_time_s.mean()),
            "mean_evaluations":float(g.complete_evaluations.mean()),
            "mean_reduction_pct":float(g.evaluation_reduction_pct.mean()),
            "hit_rate":float(g.placement_hit.mean()),
        }
    gates = {
        "proposed_exact_hit_100pct": bool(proposed.placement_hit.eq(1).all()),
        "proposed_max_gap_le_1e-6": bool(proposed.relative_objective_gap.abs().max() <= 1e-6),
        "proposed_zero_capacity_violations": bool(proposed.capacity_violation.max() <= 2e-6),
        "proposed_zero_equality_violations": bool(proposed.equality_violation.max() <= 2e-7),
        "proposed_mean_eval_reduction_ge_50pct": bool(proposed.evaluation_reduction_pct.mean() >= 50.0),
        "all_scaling_hits": bool(scaling.placement_hit.eq(1).all()),
        "all_anytime_certificates_valid": bool(anytime.certificate_contains_optimum.eq(1).all()),
    }

    q = stress[stress.family=="queue_stress"].groupby("variant").expanded_nodes.mean()
    inv = stress[stress.family=="invariant_stress"].groupby("variant").expanded_nodes.mean()
    gates["queue_lp_reduces_expanded_nodes"] = bool(q.get("Queue LP on",np.inf) < q.get("Queue LP off",-np.inf))
    gates["invariant_certificate_reduces_expanded_nodes"] = bool(inv.get("Invariant certificate on",np.inf) < inv.get("Invariant certificate off",-np.inf))
    report = {
        "stage":"R6-M3 algorithmic mechanism and scaling",
        "standard_instances":int(len(proposed)),
        "by_variant":by_variant,
        "certificate_stress":stress_summary,
        "scaling":scale_summary,
        "anytime":{
            "all_certificates_valid":bool(anytime.certificate_contains_optimum.eq(1).all()),
            "exact_decision_time_s":float(anytime.loc[np.isinf(anytime.budget_s),"decision_time_s"].iloc[0]),
        },
        "gates":gates,
        "passed":bool(all(gates.values())),
    }
    (output / "r6_m3_summary.json").write_text(json.dumps(report,indent=2,sort_keys=True),encoding="utf-8")
    lines=["# HARMONIC-COOP R6-M3 Algorithmic Results","",f"**Status:** {'PASS' if report['passed'] else 'NEEDS REFINEMENT'}","","## Main findings",""]
    lines += [
        f"- Exact optimum recovery: {int(proposed.placement_hit.sum())}/{len(proposed)}.",
        f"- Mean complete-placement evaluation reduction: {proposed.evaluation_reduction_pct.mean():.2f}%.",
        f"- Mean certified-search time: {1000*proposed.decision_time_s.mean():.2f} ms.",
        f"- Maximum equality residual: {proposed.equality_violation.max():.3e}.",
        f"- Maximum capacity violation: {proposed.capacity_violation.max():.3e}.",
        "",
        "## Gates","",
    ]
    for k,v in gates.items(): lines.append(f"- {'PASS' if v else 'FAIL'}: {k}")
    (output / "R6_M3_RESULTS_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return report


def main():
    require_registered_environment("r6_m3_mechanism_campaign.py")
    ap=argparse.ArgumentParser()
    ap.add_argument("--output-dir",default="results/r6_m3_r6a9")
    ap.add_argument("--seed-start",type=int,default=930)
    ap.add_argument("--standard-seeds",type=int,default=8)
    ap.add_argument("--stress-seeds",type=int,default=8)
    ap.add_argument("--scaling-seeds",type=int,default=3)
    args=ap.parse_args()
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    standard=run_standard(out,args.seed_start,args.standard_seeds)
    stress=run_certificate_stress(out,args.seed_start+100,args.stress_seeds)
    scaling=run_scaling(out,args.seed_start+200,args.scaling_seeds)
    anytime=run_anytime(out,args.seed_start+300)
    report=summarise(out,standard,stress,scaling,anytime)
    print(json.dumps(report,indent=2,sort_keys=True))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance, make_engine, safe_eval
from harmonic_coop.registered_environment import require_registered_environment


def choose_top3(records: list[dict], score_key: str) -> dict | None:
    feasible = [r for r in records if np.isfinite(r[score_key]) and r["harmonic_feasible"]]
    feasible.sort(key=lambda r: (r[score_key], r["placement"]))
    if not feasible:
        return None
    return min(feasible[:3], key=lambda r: (r["harmonic_objective"], r["placement"]))


def main() -> None:
    require_registered_environment("r5a4_matched_screen_audit.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="results/r5a4")
    ap.add_argument("--seed-start", type=int, default=960)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--regimes", default=",".join(REGIMES.keys()))
    args = ap.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    selected_regimes = tuple(x.strip() for x in args.regimes.split(",") if x.strip())

    for regime in selected_regimes:
        for seed in range(args.seed_start, args.seed_start + args.n_seeds):
            plant, tasks, kwargs, link_state, server_state = build_instance(AuditSpec(), seed, regime)
            eng = make_engine(plant, kwargs, link_state, server_state, candidate_pool=None)
            recs = []
            for placement in itertools.product(plant.servers, repeat=len(tasks)):
                placement = tuple(int(x) for x in placement)
                p = safe_eval(eng, tasks, placement, "particular")
                topo = p if p.feasible else safe_eval(eng, tasks, placement, "feasibility_projection")
                graph = safe_eval(eng, tasks, placement, "graph_shortest")
                harm = safe_eval(eng, tasks, placement, "harmonic")
                recs.append({
                    "placement": ";".join(map(str, placement)),
                    "topology_screen_score": float(topo.objective) if topo.feasible else np.inf,
                    "graph_screen_score": float(graph.objective) if graph.feasible else np.inf,
                    "harmonic_objective": float(harm.objective) if harm.feasible else np.inf,
                    "harmonic_feasible": int(harm.feasible),
                    "graph_feasible": int(graph.feasible),
                    "topology_feasible": int(topo.feasible),
                    "capacity_violation": float(harm.routing.capacity_violation),
                    "equality_violation": float(harm.routing.equality_violation),
                })
            exacts = [r for r in recs if r["harmonic_feasible"]]
            exacts.sort(key=lambda r: (r["harmonic_objective"], r["placement"]))
            exact = exacts[0]
            topo_sel = choose_top3(recs, "topology_screen_score")
            graph_sel = choose_top3(recs, "graph_screen_score")
            if topo_sel is None:
                raise RuntimeError(f"no topology-screen selection {regime}/{seed}")
            denom = max(abs(exact["harmonic_objective"]), 1e-12)
            row = {
                "regime": regime, "seed": seed, "total_placements": len(recs),
                "harmonic_feasible_placements": len(exacts),
                "exact_placement": exact["placement"], "exact_objective": exact["harmonic_objective"],
                "topology_selected": topo_sel["placement"],
                "topology_hit": int(topo_sel["placement"] == exact["placement"]),
                "topology_gap": (topo_sel["harmonic_objective"] - exact["harmonic_objective"]) / denom,
                "graph_selected": "" if graph_sel is None else graph_sel["placement"],
                "graph_hit": int(graph_sel is not None and graph_sel["placement"] == exact["placement"]),
                "graph_gap": np.inf if graph_sel is None else (graph_sel["harmonic_objective"] - exact["harmonic_objective"]) / denom,
                "screen_action_changed": int(graph_sel is None or topo_sel["placement"] != graph_sel["placement"]),
                "topology_capacity_violation": topo_sel["capacity_violation"],
                "topology_equality_violation": topo_sel["equality_violation"],
                "graph_capacity_violation": np.nan if graph_sel is None else graph_sel["capacity_violation"],
                "graph_equality_violation": np.nan if graph_sel is None else graph_sel["equality_violation"],
            }
            rows.append(row)
            print("SCREEN", regime, seed, row["topology_hit"], row["graph_hit"], flush=True)

    suffix = "_" + "-".join(selected_regimes) if set(selected_regimes) != set(REGIMES) else ""
    with (out / f"matched_screen_audit{suffix}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    summary = {}
    for regime in selected_regimes:
        rr = [r for r in rows if r["regime"] == regime]
        summary[regime] = {
            "n": len(rr),
            "topology_hit_rate": float(np.mean([r["topology_hit"] for r in rr])),
            "graph_hit_rate": float(np.mean([r["graph_hit"] for r in rr])),
            "topology_mean_gap": float(np.mean([r["topology_gap"] for r in rr])),
            "graph_mean_gap": float(np.mean([r["graph_gap"] for r in rr])),
            "topology_worst_gap": float(np.max([r["topology_gap"] for r in rr])),
            "graph_worst_gap": float(np.max([r["graph_gap"] for r in rr])),
            "action_change_rate": float(np.mean([r["screen_action_changed"] for r in rr])),
        }
    (out / f"matched_screen_audit_summary{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

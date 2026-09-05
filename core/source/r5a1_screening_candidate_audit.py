from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from harmonic_coop.cell_complex import CellComplex
from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.scenario import Plant, Task
from harmonic_coop.registered_environment import require_registered_environment


@dataclass(frozen=True)
class AuditSpec:
    name: str = "S16"
    rows: int = 4
    cols: int = 4
    beta_1: int = 3
    K: int = 3
    n_servers: int = 6


REGIMES = {

    "nominal": (1.00, 1.00, False),
    "tight": (0.72, 0.86, False),
    "very_tight_loaded": (0.58, 0.78, True),
}


def grid(rows: int, cols: int) -> tuple[list[tuple[int, int]], list[tuple[int, ...]]]:
    def node(r: int, c: int) -> int:
        return r * cols + c

    edges: list[tuple[int, int]] = []
    faces: list[tuple[int, ...]] = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append((node(r, c), node(r, c + 1)))
            if r + 1 < rows:
                edges.append((node(r, c), node(r + 1, c)))
    for r in range(rows - 1):
        for c in range(cols - 1):
            faces.append((node(r, c), node(r, c + 1), node(r + 1, c + 1), node(r + 1, c)))
    return edges, faces


def build_instance(spec: AuditSpec, seed: int, regime: str):
    cap_scale, routing_window, loaded = REGIMES[regime]
    edges, all_faces = grid(spec.rows, spec.cols)
    n_faces = len(all_faces) - spec.beta_1
    cx = CellComplex(spec.rows * spec.cols, edges, all_faces[:n_faces])
    cx.check_chain_complex()
    Hs = harmonic_basis(cx)
    if Hs.beta_1 != spec.beta_1:
        raise AssertionError((Hs.beta_1, spec.beta_1))

    rng = np.random.default_rng(2_026_000 + seed)
    perimeter = [
        0,
        spec.cols - 1,
        (spec.rows - 1) * spec.cols,
        spec.rows * spec.cols - 1,
        spec.cols + (spec.cols - 1),
        (spec.rows - 2) * spec.cols,
    ]
    servers = perimeter[: spec.n_servers]
    gateways = [v for v in range(cx.n_nodes) if v not in set(servers)]
    speed = np.full(cx.n_nodes, 0.35)
    speed[servers] = rng.uniform(0.85, 1.90, size=len(servers))
    queue_cap = np.full(cx.n_nodes, 100.0)
    queue_cap[servers] = rng.uniform(15.0, 27.0, size=len(servers))
    link_cap = cap_scale * rng.uniform(1.80, 3.80, size=cx.n_edges)
    workflows = all_faces[: max(spec.K, n_faces)]
    plant = Plant(cx, speed, queue_cap, link_cap, workflows, gateways, servers)

    arrivals = np.sort(rng.uniform(0.0, 0.30, size=spec.K))
    median_speed = float(np.median(speed[servers]))
    median_link = float(np.median(link_cap))
    server_set = set(servers)
    tasks: list[Task] = []
    for k in range(spec.K):
        face = workflows[k]
        origin = next(v for v in face if v not in server_set)
        stage_load = rng.uniform(0.55, 1.35, size=len(face))
        data_size = rng.uniform(0.42, 0.96, size=len(face))
        expected_compute = float(np.sum(stage_load)) / max(median_speed, 1e-9)
        expected_network = 3.0 * float(data_size[0]) / max(median_link, 1e-9)
        deadline = float(arrivals[k] + 0.84 * (expected_compute + expected_network + 0.2))
        tasks.append(Task(k, k, float(arrivals[k]), deadline, stage_load, data_size, int(origin)))

    link_state = np.zeros(cx.n_edges)
    server_state = np.zeros(cx.n_nodes)
    if loaded:
        t = float(max(arrivals))
        link_state = t + rng.uniform(0.0, 0.18, size=cx.n_edges)
        server_state[servers] = t + rng.uniform(0.0, 0.40, size=len(servers))

    kwargs = dict(
        batch_size=spec.K,
        routing_window=routing_window,
        candidate_pool=None,
        max_coordinate_passes=3,
        pairwise_refinement=True,
        max_pairwise_passes=2,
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
    return plant, tasks, kwargs, link_state, server_state


def make_engine(plant, kwargs, link_state, server_state, *, candidate_pool=None):
    kw = dict(kwargs)
    kw["candidate_pool"] = candidate_pool
    eng = DynamicHarmonicOffloadingEngine(plant, **kw)
    eng._link_available = np.asarray(link_state, float).copy()
    eng._server_available = np.asarray(server_state, float).copy()
    return eng


def safe_eval(eng, tasks, placement, mode):
    ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    t = max(float(x.arrival) for x in ordered)
    return eng._evaluate(ordered, tuple(placement), t, solver_tol=1e-7, mode_override=mode)


def main() -> None:
    require_registered_environment("r5a1_screening_candidate_audit.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="results/r5a1")
    ap.add_argument("--seed-start", type=int, default=900)
    ap.add_argument("--n-seeds", type=int, default=20)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = AuditSpec()
    rows: list[dict] = []
    summary_rows: list[dict] = []

    for regime in REGIMES:
        for seed in range(args.seed_start, args.seed_start + args.n_seeds):
            plant, tasks, kwargs, link_state, server_state = build_instance(spec, seed, regime)
            eng_all = make_engine(plant, kwargs, link_state, server_state, candidate_pool=None)
            eng_top3 = make_engine(plant, kwargs, link_state, server_state, candidate_pool=3)
            ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
            decision_time = max(float(t.arrival) for t in ordered)

            best_all = None
            best_all_obj = np.inf
            best_top3 = None
            best_top3_obj = np.inf
            counts = {
                "both_feasible": 0,
                "particular_infeasible_harmonic_feasible": 0,
                "both_infeasible": 0,
                "particular_feasible_harmonic_infeasible": 0,
            }
            top3_sets = [tuple(eng_top3._candidate_servers(t, decision_time)) for t in ordered]
            top3_placements = set(itertools.product(*top3_sets))

            for placement in itertools.product(plant.servers, repeat=len(ordered)):
                placement = tuple(int(x) for x in placement)
                p = safe_eval(eng_all, ordered, placement, "particular")
                h = safe_eval(eng_all, ordered, placement, "harmonic")
                if p.feasible and h.feasible:
                    cls = "both_feasible"
                elif (not p.feasible) and h.feasible:
                    cls = "particular_infeasible_harmonic_feasible"
                elif p.feasible and (not h.feasible):
                    cls = "particular_feasible_harmonic_infeasible"
                else:
                    cls = "both_infeasible"
                counts[cls] += 1
                if h.feasible and h.objective < best_all_obj:
                    best_all_obj = float(h.objective)
                    best_all = placement
                if h.feasible and placement in top3_placements and h.objective < best_top3_obj:
                    best_top3_obj = float(h.objective)
                    best_top3 = placement
                rows.append({
                    "scale": spec.name,
                    "regime": regime,
                    "seed": seed,
                    "placement": ";".join(map(str, placement)),
                    "classification": cls,
                    "particular_feasible": int(p.feasible),
                    "harmonic_feasible": int(h.feasible),
                    "particular_capacity_violation": float(p.routing.capacity_violation),
                    "harmonic_capacity_violation": float(h.routing.capacity_violation),
                    "particular_objective": float(p.objective),
                    "harmonic_objective": float(h.objective),
                    "in_top3_product": int(placement in top3_placements),
                })

            if best_all is None:
                raise RuntimeError(f"no harmonic-feasible placement: {regime} {seed}")
            if best_top3 is None:
                top3_gap = np.inf
                top3_hit = False
            else:
                top3_gap = (best_top3_obj - best_all_obj) / max(abs(best_all_obj), 1e-12)
                top3_hit = best_top3 == best_all

            false_rejects = counts["particular_infeasible_harmonic_feasible"]
            harmonic_feasible_count = counts["both_feasible"] + false_rejects

            eng_r5 = make_engine(plant, kwargs, link_state, server_state, candidate_pool=None)
            eng_r5.particular_screened_placement = True
            eng_r5.feasibility_corrected_screening = True
            eng_r5.search_policy = "exhaustive_screen"
            eng_r5.max_exhaustive_placements = 5000
            eng_r5.harmonic_shortlist_size = 8
            eng_r5.shortlist_solver_tol = 1e-7
            r5_batch = eng_r5.decide_batch(ordered)
            r5_gap = (float(r5_batch.objective) - best_all_obj) / max(abs(best_all_obj), 1e-12)

            summary_rows.append({
                "scale": spec.name,
                "regime": regime,
                "seed": seed,
                **counts,
                "total_placements": len(plant.servers) ** len(ordered),
                "harmonic_feasible_placements": harmonic_feasible_count,
                "screen_false_rejection_rate_all_placements": false_rejects / max(len(plant.servers) ** len(ordered), 1),
                "screen_false_rejection_rate_harmonic_feasible": false_rejects / max(harmonic_feasible_count, 1),
                "best_all_placement": ";".join(map(str, best_all)),
                "best_top3_placement": "" if best_top3 is None else ";".join(map(str, best_top3)),
                "top3_global_hit": int(top3_hit),
                "top3_relative_gap": float(top3_gap),
                "top3_candidate_product_size": len(top3_placements),
                "r5_selected_placement": ";".join(map(str, r5_batch.placement)),
                "r5_global_hit": int(tuple(r5_batch.placement) == best_all),
                "r5_relative_gap": float(r5_gap),
                "r5_decision_time_ms": 1000.0 * float(r5_batch.decision_time_s),
                "r5_n_screening_and_final_solves": int(r5_batch.n_routing_solves),
            })
            print(regime, seed, counts, "top3_hit", top3_hit, "gap", top3_gap,
                  "r5_hit", tuple(r5_batch.placement) == best_all, "r5_gap", r5_gap, flush=True)

    with (out / "r5a1_placement_classification.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with (out / "r5a1_instance_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        w.writeheader(); w.writerows(summary_rows)

    aggregate = {}
    for regime in REGIMES:
        rr = [r for r in summary_rows if r["regime"] == regime]
        total_false = sum(r["particular_infeasible_harmonic_feasible"] for r in rr)
        total_hf = sum(r["harmonic_feasible_placements"] for r in rr)
        aggregate[regime] = {
            "instances": len(rr),
            "false_rejections": int(total_false),
            "harmonic_feasible_placements": int(total_hf),
            "false_rejection_rate_harmonic_feasible": total_false / max(total_hf, 1),
            "instances_with_false_rejection": int(sum(r["particular_infeasible_harmonic_feasible"] > 0 for r in rr)),
            "top3_global_hit_rate": float(np.mean([r["top3_global_hit"] for r in rr])),
            "top3_mean_relative_gap": float(np.mean([r["top3_relative_gap"] for r in rr if np.isfinite(r["top3_relative_gap"])])),
            "top3_worst_relative_gap": float(np.max([r["top3_relative_gap"] for r in rr if np.isfinite(r["top3_relative_gap"])])),
            "r5_global_hit_rate": float(np.mean([r["r5_global_hit"] for r in rr])),
            "r5_mean_relative_gap": float(np.mean([r["r5_relative_gap"] for r in rr])),
            "r5_worst_relative_gap": float(np.max([r["r5_relative_gap"] for r in rr])),
            "r5_mean_decision_time_ms": float(np.mean([r["r5_decision_time_ms"] for r in rr])),
        }
    gates = {
        "no_particular_feasible_harmonic_infeasible": all(r["particular_feasible_harmonic_infeasible"] == 0 for r in summary_rows),
        "screen_false_rejection_negligible": sum(r["particular_infeasible_harmonic_feasible"] for r in summary_rows) == 0,
        "top3_global_hit_at_least_95pct": float(np.mean([r["top3_global_hit"] for r in summary_rows])) >= 0.95,
        "top3_worst_gap_below_0_5pct": max(r["top3_relative_gap"] for r in summary_rows if np.isfinite(r["top3_relative_gap"])) <= 0.005,
        "r5_global_hit_at_least_95pct": float(np.mean([r["r5_global_hit"] for r in summary_rows])) >= 0.95,
        "r5_worst_gap_below_0_5pct": max(r["r5_relative_gap"] for r in summary_rows) <= 0.005,
    }
    report = {
        "audit": "R5-A1 screening-feasibility and candidate-truncation audit",
        "spec": asdict(spec),
        "regimes": REGIMES,
        "aggregate": aggregate,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    (out / "r5a1_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

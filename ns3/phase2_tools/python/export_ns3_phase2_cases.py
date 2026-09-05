from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

METHODS = (
    "harmonic_coop",
    "data_msga_sahni2019",
    "mhmt_pco_sahni2021",
    "tors_li2025",
    "maxmin_braun2001",
)
METHOD_LABELS = {
    "harmonic_coop": "HARMONIC-COOP",
    "data_msga_sahni2019": "DATA-MSGA",
    "mhmt_pco_sahni2021": "MH-MT-PCO",
    "tors_li2025": "TORS",
    "maxmin_braun2001": "Max-Min",
}
ADJUST_PASSES = {
    "harmonic_coop": None,
    "data_msga_sahni2019": 2,
    "mhmt_pco_sahni2021": 2,
    "tors_li2025": 0,
    "maxmin_braun2001": 0,
}


def _resolve_source_root(path: str | Path) -> Path:
    p = Path(path).expanduser().resolve()
    if (p / "harmonic_coop").is_dir():
        return p
    if (p / "source" / "harmonic_coop").is_dir():
        return p / "source"
    raise FileNotFoundError(
        f"Could not find harmonic_coop under {p}. Pass --source-root to the final R7 source directory."
    )


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _copy_phase1_harmonic_inputs(phase1_cases: Path, scenario_id: str, case_dir: Path) -> dict:
    src = phase1_cases / scenario_id
    if not src.is_dir():
        raise FileNotFoundError(f"Missing Phase-1 scenario: {src}")
    case_dir.mkdir(parents=True, exist_ok=True)
    for name in ("edges.csv", "servers.csv", "tasks.csv", "traffic.csv"):
        shutil.copy2(src / name, case_dir / name)
    metadata = json.loads((src / "metadata.json").read_text())
    return metadata


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export the predeclared five-method registered-feasible ns-3 Phase-2 comparison."
    )
    ap.add_argument("--source-root", required=True, help="Path to HARMONIC_COOP_FINAL_CODE_R7/source")
    ap.add_argument("--phase1-cases", required=True, help="Existing Phase-1 cases folder; anchors HARMONIC inputs")
    ap.add_argument("--output-dir", default="phase2_cases")
    ap.add_argument("--seed-start", type=int, default=900)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--regimes", default="nominal,tight,very_tight_loaded")
    ap.add_argument("--bytes-per-volume", type=float, default=1_000_000.0)
    args = ap.parse_args()

    source_root = _resolve_source_root(args.source_root)
    phase1_cases = Path(args.phase1_cases).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source_root))

    from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance, make_engine
    from harmonic_coop.final_policy import (
        FINAL_SEARCH_TOL,
        R5A8_TAIL_LATENCY_WEIGHT,
        R6_CERTIFIED_SOLVER_TOL,
        r6_certified_policy_kwargs,
    )
    from harmonic_coop.published_baselines_r7 import WorkflowConstrainedPublishedEngineR7
    from harmonic_coop.registered_environment import require_registered_environment

    require_registered_environment("export_ns3_phase2_cases.py")

    selected = [x.strip() for x in args.regimes.split(",") if x.strip()]
    unknown = set(selected) - set(REGIMES)
    if unknown:
        raise ValueError(f"Unknown regimes: {sorted(unknown)}")

    spec = AuditSpec()
    manifest_rows: list[dict] = []
    parity_rows: list[dict] = []

    for regime in selected:
        for seed in range(args.seed_start, args.seed_start + args.n_seeds):
            scenario_id = f"{regime}_seed{seed}"
            plant, tasks, kwargs, link_state, server_state = build_instance(spec, seed, regime)
            tasks = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
            decision_time = max(float(t.arrival) for t in tasks)

            for method in METHODS:
                case_id = f"{scenario_id}__{method}"
                case_dir = output_dir / case_id
                case_dir.mkdir(parents=True, exist_ok=True)

                if method == "harmonic_coop":


                    p1meta = _copy_phase1_harmonic_inputs(phase1_cases, scenario_id, case_dir)



                    merged = dict(kwargs)
                    merged.update(r6_certified_policy_kwargs("harmonic", time_budget_s=None))
                    merged["routing_window"] = kwargs["routing_window"]
                    merged["precomputed_harmonic"] = kwargs["precomputed_harmonic"]
                    merged["backlog_cost"] = kwargs["backlog_cost"]
                    eng = make_engine(plant, merged, link_state, server_state, candidate_pool=None)
                    batch = eng.decide_batch(tasks)
                    frozen_placement = tuple(int(x) for x in p1meta["placement"])
                    parity_ok = tuple(int(x) for x in batch.placement) == frozen_placement
                    if not parity_ok:
                        raise RuntimeError(
                            f"Phase-1 parity failure for {scenario_id}: {batch.placement} != {frozen_placement}"
                        )
                    parity_rows.append({
                        "scenario_id": scenario_id,
                        "placement_match": 1,
                        "phase1_objective": float(p1meta["model_objective"]),
                        "phase2_recheck_objective": float(batch.objective),
                        "objective_abs_diff": abs(float(p1meta["model_objective"]) - float(batch.objective)),
                    })
                    metadata = dict(p1meta)
                    metadata.update({
                        "phase": 2,
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "scenario_id": scenario_id,
                        "case_id": case_id,
                        "decision_time_s": float(batch.decision_time_s),
                        "coordinate_passes": None,
                        "phase1_anchor": True,
                        "phase1_placement_parity": True,
                    })
                    (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
                    n_traffic = sum(1 for _ in (case_dir / "traffic.csv").open()) - 1
                    manifest_rows.append({
                        "case_id": case_id,
                        "scenario_id": scenario_id,
                        "regime": regime,
                        "seed": seed,
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "n_edges": plant.cx.n_edges,
                        "n_task_edge_flows": n_traffic,
                        "model_objective": float(batch.objective),
                        "decision_time_s": float(batch.decision_time_s),
                        "registered_feasible": 1,
                    })
                    continue

                kw = dict(kwargs)


                kw.update({
                    "tail_latency_weight": R5A8_TAIL_LATENCY_WEIGHT,
                    "search_solver_tol": FINAL_SEARCH_TOL,
                    "final_solver_tol": R6_CERTIFIED_SOLVER_TOL,
                })
                eng = WorkflowConstrainedPublishedEngineR7(
                    plant,
                    published_mode=method,
                    solver_mode="harmonic",
                    rng_seed=seed,
                    adaptation_coordinate_passes=int(ADJUST_PASSES[method]),
                    **kw,
                )
                eng._link_available = np.asarray(link_state, float).copy()
                eng._server_available = np.asarray(server_state, float).copy()
                batch = eng.decide_batch(tasks)
                if len(batch.decisions) != len(tasks):
                    raise RuntimeError(f"Unexpected split batch for {case_id}")
                max_workflow = max((float(d.workflow_violation) for d in batch.decisions), default=0.0)
                if batch.capacity_violation > 1e-9 or batch.equality_violation > 1e-8 or max_workflow > 1e-8:
                    raise RuntimeError(
                        f"Refusing infeasible registered baseline {case_id}: "
                        f"capacity={batch.capacity_violation}, equality={batch.equality_violation}, workflow={max_workflow}"
                    )

                edges_rows: list[dict] = []
                for e, (u, v) in enumerate(plant.cx.edges):
                    capacity_model = float(plant.link_capacity[e])
                    edges_rows.append({
                        "edge_id": e,
                        "u": int(u),
                        "v": int(v),
                        "capacity_model_volume_per_s": f"{capacity_model:.17g}",
                        "capacity_payload_Bps": f"{capacity_model * args.bytes_per_volume:.17g}",
                        "backlog_s": f"{max(float(link_state[e]) - decision_time, 0.0):.17g}",
                    })
                _write_csv(case_dir / "edges.csv",
                           ["edge_id", "u", "v", "capacity_model_volume_per_s", "capacity_payload_Bps", "backlog_s"],
                           edges_rows)

                servers_rows: list[dict] = []
                for s in plant.servers:
                    servers_rows.append({
                        "server_id": int(s),
                        "speed_model_work_per_s": f"{float(plant.server_speed[s]):.17g}",
                        "initial_available_rel_s": f"{max(float(server_state[s]) - decision_time, 0.0):.17g}",
                    })
                _write_csv(case_dir / "servers.csv",
                           ["server_id", "speed_model_work_per_s", "initial_available_rel_s"],
                           servers_rows)

                task_rows: list[dict] = []
                traffic_rows: list[dict] = []
                for k, (task, d) in enumerate(zip(tasks, batch.decisions)):
                    flow = np.asarray(d.commodity_flow, dtype=float)
                    if flow.shape != (plant.cx.n_edges,):
                        raise RuntimeError((case_id, k, flow.shape, plant.cx.n_edges))
                    data_volume = float(d.data_volume)
                    task_rows.append({
                        "task_index": k,
                        "task_id": int(d.task_id),
                        "source": int(d.source),
                        "server": int(d.server),
                        "arrival_rel_s": f"{float(d.arrival) - decision_time:.17g}",
                        "deadline_rel_s": f"{float(d.deadline) - decision_time:.17g}",
                        "data_volume_model": f"{data_volume:.17g}",
                        "compute_load_model": f"{float(d.compute_load):.17g}",
                        "compute_time_s": f"{float(d.compute_load) / max(float(plant.server_speed[d.server]), 1e-15):.17g}",
                        "model_network_delay_s": f"{float(d.network_delay):.17g}",
                        "model_completion_rel_s": f"{float(d.completion) - decision_time:.17g}",
                        "model_deadline_met": int(bool(d.met_deadline)),
                        "workflow_violation": f"{float(d.workflow_violation):.17g}",
                    })
                    for e, xe in enumerate(flow):
                        amount = abs(float(xe))
                        if amount <= 1e-14:
                            continue
                        traffic_rows.append({
                            "edge_id": e,
                            "task_index": k,
                            "task_id": int(d.task_id),
                            "flow_sign": 1 if xe >= 0 else -1,
                            "abs_flow_model": f"{amount:.17g}",
                            "payload_bytes": max(1, int(round(amount * args.bytes_per_volume))),
                            "flow_weight_over_task_volume": f"{amount / max(data_volume, 1e-15):.17g}",
                            "dst_port": 10000 + k,
                        })
                _write_csv(case_dir / "tasks.csv",
                           ["task_index", "task_id", "source", "server", "arrival_rel_s", "deadline_rel_s",
                            "data_volume_model", "compute_load_model", "compute_time_s", "model_network_delay_s",
                            "model_completion_rel_s", "model_deadline_met", "workflow_violation"], task_rows)
                _write_csv(case_dir / "traffic.csv",
                           ["edge_id", "task_index", "task_id", "flow_sign", "abs_flow_model", "payload_bytes",
                            "flow_weight_over_task_volume", "dst_port"], traffic_rows)

                metadata = {
                    "phase": 2,
                    "case_id": case_id,
                    "scenario_id": scenario_id,
                    "regime": regime,
                    "seed": seed,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "coordinate_passes": ADJUST_PASSES[method],
                    "decision_time_model_s": decision_time,
                    "decision_time_s": float(batch.decision_time_s),
                    "bytes_per_volume": args.bytes_per_volume,
                    "placement": list(map(int, batch.placement)),
                    "beta_1": int(batch.beta_1),
                    "model_objective": float(batch.objective),
                    "model_realised_objective": float(batch.realised_objective),
                    "capacity_violation": float(batch.capacity_violation),
                    "equality_violation": float(batch.equality_violation),
                    "max_workflow_violation": max_workflow,
                    "registered_feasible": True,
                    "n_nodes": int(plant.cx.n_nodes),
                    "n_edges": int(plant.cx.n_edges),
                    "n_tasks": len(tasks),
                    "scope": (
                        "Predeclared Phase-2 comparison. Placement is selected by the frozen method adaptation; "
                        "the selected placement is then routed through the common registered node-face harmonic response "
                        "before ns-3 packet-service replay."
                    ),
                }
                (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

                manifest_rows.append({
                    "case_id": case_id,
                    "scenario_id": scenario_id,
                    "regime": regime,
                    "seed": seed,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "n_edges": plant.cx.n_edges,
                    "n_task_edge_flows": len(traffic_rows),
                    "model_objective": float(batch.objective),
                    "decision_time_s": float(batch.decision_time_s),
                    "registered_feasible": 1,
                })
                print(
                    f"exported {case_id}: placement={batch.placement} J={batch.objective:.6f} "
                    f"flows={len(traffic_rows)} decision_ms={1000*batch.decision_time_s:.2f}",
                    flush=True,
                )

    _write_csv(output_dir / "manifest.csv",
               ["case_id", "scenario_id", "regime", "seed", "method", "method_label", "n_edges",
                "n_task_edge_flows", "model_objective", "decision_time_s", "registered_feasible"], manifest_rows)
    _write_csv(output_dir / "phase1_harmonic_parity.csv",
               ["scenario_id", "placement_match", "phase1_objective", "phase2_recheck_objective", "objective_abs_diff"],
               parity_rows)

    expected = len(selected) * args.n_seeds * len(METHODS)
    if len(manifest_rows) != expected:
        raise RuntimeError(f"Expected {expected} exported method-cases, got {len(manifest_rows)}")
    print(f"wrote {len(manifest_rows)} Phase-2 method-cases to {output_dir}")
    print(f"HARMONIC Phase-1 parity checks: {len(parity_rows)} / {len(selected)*args.n_seeds}")


if __name__ == "__main__":
    main()

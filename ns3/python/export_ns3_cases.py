from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def _resolve_source_root(path: str | Path) -> Path:
    p = Path(path).expanduser().resolve()
    if (p / "harmonic_coop").is_dir():
        return p
    if (p / "source" / "harmonic_coop").is_dir():
        return p / "source"
    raise FileNotFoundError(
        f"Could not find harmonic_coop package under {p}. Pass --source-root to the final code's source directory."
    )


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export registered HARMONIC-COOP batches for ns-3 service-edge replay.")
    ap.add_argument("--source-root", required=True, help="Path to HARMONIC_COOP_FINAL_CODE_R7/source")
    ap.add_argument("--output-dir", default="cases", help="Directory for exported ns-3 cases")
    ap.add_argument("--seed-start", type=int, default=900)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--regimes", default="nominal,tight,very_tight_loaded")
    ap.add_argument("--bytes-per-volume", type=float, default=1_000_000.0,
                    help="Scale from model traffic-volume units to application payload bytes. Time ratios are preserved.")
    args = ap.parse_args()

    source_root = _resolve_source_root(args.source_root)
    sys.path.insert(0, str(source_root))

    from r5a1_screening_candidate_audit import AuditSpec, REGIMES, build_instance, make_engine
    from harmonic_coop.final_policy import r6_certified_policy_kwargs

    selected = [x.strip() for x in args.regimes.split(",") if x.strip()]
    unknown = set(selected) - set(REGIMES)
    if unknown:
        raise ValueError(f"Unknown regimes: {sorted(unknown)}")

    def make_r7_engine(plant, kwargs, link_state, server_state):
        merged = dict(kwargs)
        merged.update(r6_certified_policy_kwargs("harmonic", time_budget_s=None))

        merged["routing_window"] = kwargs["routing_window"]
        merged["precomputed_harmonic"] = kwargs["precomputed_harmonic"]
        merged["backlog_cost"] = kwargs["backlog_cost"]
        return make_engine(plant, merged, link_state, server_state, candidate_pool=None)

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict] = []
    spec = AuditSpec()

    for regime in selected:
        for seed in range(args.seed_start, args.seed_start + args.n_seeds):
            plant, tasks, kwargs, link_state, server_state = build_instance(spec, seed, regime)
            tasks = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
            decision_time = max(float(t.arrival) for t in tasks)
            eng = make_r7_engine(plant, kwargs, link_state, server_state)
            batch = eng.decide_batch(tasks)
            if len(batch.decisions) != len(tasks):
                raise RuntimeError(f"Unexpected split batch for {regime}/{seed}: {len(batch.decisions)} decisions")
            if batch.capacity_violation > 1e-9 or batch.equality_violation > 1e-8:
                raise RuntimeError(
                    f"Refusing to export infeasible case {regime}/{seed}: "
                    f"capacity={batch.capacity_violation}, equality={batch.equality_violation}"
                )

            case_id = f"{regime}_seed{seed}"
            case_dir = output_dir / case_id
            case_dir.mkdir(parents=True, exist_ok=True)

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
            _write_csv(
                case_dir / "edges.csv",
                ["edge_id", "u", "v", "capacity_model_volume_per_s", "capacity_payload_Bps", "backlog_s"],
                edges_rows,
            )

            servers_rows: list[dict] = []
            for s in plant.servers:
                servers_rows.append({
                    "server_id": int(s),
                    "speed_model_work_per_s": f"{float(plant.server_speed[s]):.17g}",
                    "initial_available_rel_s": f"{max(float(server_state[s]) - decision_time, 0.0):.17g}",
                })
            _write_csv(
                case_dir / "servers.csv",
                ["server_id", "speed_model_work_per_s", "initial_available_rel_s"],
                servers_rows,
            )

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
                    payload_bytes = max(1, int(round(amount * args.bytes_per_volume)))
                    traffic_rows.append({
                        "edge_id": e,
                        "task_index": k,
                        "task_id": int(d.task_id),
                        "flow_sign": 1 if xe >= 0 else -1,
                        "abs_flow_model": f"{amount:.17g}",
                        "payload_bytes": payload_bytes,
                        "flow_weight_over_task_volume": f"{amount / max(data_volume, 1e-15):.17g}",
                        "dst_port": 10000 + k,
                    })

            _write_csv(
                case_dir / "tasks.csv",
                [
                    "task_index", "task_id", "source", "server", "arrival_rel_s", "deadline_rel_s",
                    "data_volume_model", "compute_load_model", "compute_time_s", "model_network_delay_s",
                    "model_completion_rel_s", "model_deadline_met", "workflow_violation",
                ],
                task_rows,
            )
            _write_csv(
                case_dir / "traffic.csv",
                [
                    "edge_id", "task_index", "task_id", "flow_sign", "abs_flow_model", "payload_bytes",
                    "flow_weight_over_task_volume", "dst_port",
                ],
                traffic_rows,
            )

            metadata = {
                "case_id": case_id,
                "regime": regime,
                "seed": seed,
                "decision_time_model_s": decision_time,
                "bytes_per_volume": args.bytes_per_volume,
                "placement": list(map(int, batch.placement)),
                "beta_1": int(batch.beta_1),
                "model_objective": float(batch.objective),
                "model_realised_objective": float(batch.realised_objective),
                "capacity_violation": float(batch.capacity_violation),
                "equality_violation": float(batch.equality_violation),
                "certified_optimal": bool(batch.certified_optimal),
                "certified_relative_gap": float(batch.certified_relative_gap),
                "n_nodes": int(plant.cx.n_nodes),
                "n_edges": int(plant.cx.n_edges),
                "n_tasks": len(tasks),
                "scope": (
                    "Independent ns-3 point-to-point service-edge replay of the selected aggregate physical-edge loads. "
                    "This phase validates shared packet serialization/queue service, not IP path selection, TSN gating, "
                    "wireless propagation, loss, retransmission, or protocol semantics."
                ),
            }
            (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

            manifest_rows.append({
                "case_id": case_id,
                "regime": regime,
                "seed": seed,
                "n_edges": plant.cx.n_edges,
                "n_task_edge_flows": len(traffic_rows),
                "model_objective": batch.objective,
                "certified_optimal": int(bool(batch.certified_optimal)),
            })
            print(f"exported {case_id}: {len(traffic_rows)} task-edge flows")

    _write_csv(
        output_dir / "manifest.csv",
        ["case_id", "regime", "seed", "n_edges", "n_task_edge_flows", "model_objective", "certified_optimal"],
        manifest_rows,
    )
    print(f"wrote {len(manifest_rows)} cases to {output_dir}")


if __name__ == "__main__":
    main()

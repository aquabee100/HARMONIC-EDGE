from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def server_replay(tasks: pd.DataFrame, servers: pd.DataFrame, ns3_network_delay: dict[int, float]):
    avail = {int(r.server_id): float(r.initial_available_rel_s) for r in servers.itertuples(index=False)}
    rows = []
    for r in tasks.sort_values("task_index").itertuples(index=False):
        k = int(r.task_index)
        s = int(r.server)
        net = float(ns3_network_delay[k])
        network_finish = max(float(r.arrival_rel_s), 0.0) + net
        start = max(network_finish, avail.get(s, 0.0), float(r.arrival_rel_s))
        completion = start + float(r.compute_time_s)
        avail[s] = completion
        rows.append((k, network_finish, start, completion))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate ns-3 service-edge replay into task-level HARMONIC-COOP validation metrics.")
    ap.add_argument("--cases-dir", required=True)
    ap.add_argument("--output-dir", default="ns3_analysis")
    args = ap.parse_args()

    cases_dir = Path(args.cases_dir).resolve()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(cases_dir / "manifest.csv")
    all_rows = []
    edge_rows_all = []

    for mr in manifest.itertuples(index=False):
        case_dir = cases_dir / mr.case_id
        result_path = case_dir / "edge_results.csv"
        if not result_path.exists():
            print(f"skip {mr.case_id}: no edge_results.csv")
            continue
        tasks = pd.read_csv(case_dir / "tasks.csv")
        traffic = pd.read_csv(case_dir / "traffic.csv")
        servers = pd.read_csv(case_dir / "servers.csv")
        results = pd.read_csv(result_path)
        joined = traffic.merge(
            results, on=["edge_id", "task_index"], how="left", validate="one_to_one", suffixes=("_requested", "_reported")
        )
        if joined["last_rx_s"].isna().any():
            raise RuntimeError(f"Missing ns-3 edge result in {mr.case_id}")
        if (joined["rx_payload_bytes"] < joined["payload_bytes_requested"]).any():
            bad = joined[joined["rx_payload_bytes"] < joined["payload_bytes_requested"]]
            raise RuntimeError(f"Packet loss/incomplete delivery in {mr.case_id}:\n{bad.head()}")

        ns3_delay = (
            joined.assign(weighted=lambda d: d.flow_weight_over_task_volume * d.last_rx_s)
            .groupby("task_index")["weighted"].sum().to_dict()
        )
        replay = {k: (nf, st, comp) for k, nf, st, comp in server_replay(tasks, servers, ns3_delay)}

        for tr in tasks.itertuples(index=False):
            k = int(tr.task_index)
            nf, st, comp = replay[k]
            model_delay = float(tr.model_network_delay_s)
            deadline = float(tr.deadline_rel_s)
            all_rows.append({
                "case_id": mr.case_id,
                "regime": mr.regime,
                "seed": int(mr.seed),
                "task_index": k,
                "task_id": int(tr.task_id),
                "model_network_delay_s": model_delay,
                "ns3_network_delay_s": float(ns3_delay[k]),
                "delay_ratio_ns3_over_model": float(ns3_delay[k]) / max(model_delay, 1e-15),
                "model_completion_rel_s": float(tr.model_completion_rel_s),
                "ns3_completion_rel_s": comp,
                "completion_delta_ns3_minus_model_s": comp - float(tr.model_completion_rel_s),
                "model_deadline_met": int(tr.model_deadline_met),
                "ns3_deadline_met": int(comp <= deadline + 1e-12),
                "unsafe_model_hit_ns3_miss": int(bool(tr.model_deadline_met) and comp > deadline + 1e-12),
            })
        joined.insert(0, "case_id", mr.case_id)
        edge_rows_all.append(joined)

    if not all_rows:
        raise RuntimeError("No ns-3 result files found. Run the ns-3 replay first.")

    rows = pd.DataFrame(all_rows)
    rows.to_csv(out / "ns3_validation_rows.csv", index=False)
    pd.concat(edge_rows_all, ignore_index=True).to_csv(out / "ns3_edge_joined_rows.csv", index=False)

    summaries = []
    for label, sub in [("all", rows)] + [(str(r), rows[rows.regime == r]) for r in sorted(rows.regime.unique())]:
        rho = float(spearmanr(sub.model_network_delay_s, sub.ns3_network_delay_s).statistic)
        ratio = sub.delay_ratio_ns3_over_model.to_numpy(float)
        agreement = int((sub.model_deadline_met == sub.ns3_deadline_met).sum())
        summaries.append({
            "scope": label,
            "n_tasks": len(sub),
            "spearman_rho_network_delay": rho,
            "median_ns3_over_model_delay": float(np.median(ratio)),
            "min_ns3_over_model_delay": float(np.min(ratio)),
            "max_ns3_over_model_delay": float(np.max(ratio)),
            "deadline_agreement": agreement,
            "deadline_total": len(sub),
            "deadline_agreement_pct": 100.0 * agreement / len(sub),
            "unsafe_model_hit_ns3_miss": int(sub.unsafe_model_hit_ns3_miss.sum()),
            "median_completion_delta_s": float(np.median(sub.completion_delta_ns3_minus_model_s)),
        })
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "ns3_validation_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

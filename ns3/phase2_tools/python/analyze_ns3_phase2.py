from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METHOD_ORDER = ["HARMONIC-COOP", "DATA-MSGA", "MH-MT-PCO", "TORS", "Max-Min"]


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
        latency = completion - float(r.arrival_rel_s)
        rows.append((k, network_finish, start, completion, latency))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze predeclared HARMONIC-COOP ns-3 Phase-2 method comparison.")
    ap.add_argument("--cases-dir", required=True)
    ap.add_argument("--output-dir", default="phase2_analysis")
    args = ap.parse_args()

    cases_dir = Path(args.cases_dir).resolve()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(cases_dir / "manifest.csv")

    task_rows = []
    edge_rows = []
    case_rows = []

    for mr in manifest.itertuples(index=False):
        case_dir = cases_dir / mr.case_id
        result_path = case_dir / "edge_results.csv"
        if not result_path.exists():
            print(f"skip {mr.case_id}: no edge_results.csv")
            continue
        metadata = json.loads((case_dir / "metadata.json").read_text())
        tasks = pd.read_csv(case_dir / "tasks.csv")
        traffic = pd.read_csv(case_dir / "traffic.csv")
        servers = pd.read_csv(case_dir / "servers.csv")
        results = pd.read_csv(result_path)
        joined = traffic.merge(
            results,
            on=["edge_id", "task_index"],
            how="left",
            validate="one_to_one",
            suffixes=("_requested", "_reported"),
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
        replay = {k: (nf, st, comp, lat) for k, nf, st, comp, lat in server_replay(tasks, servers, ns3_delay)}

        case_task_latencies = []
        case_deadline_misses = 0
        for tr in tasks.itertuples(index=False):
            k = int(tr.task_index)
            nf, st, comp, lat = replay[k]
            model_delay = float(tr.model_network_delay_s)
            deadline = float(tr.deadline_rel_s)
            ns3_met = int(comp <= deadline + 1e-12)
            case_task_latencies.append(lat)
            case_deadline_misses += 1 - ns3_met
            task_rows.append({
                "case_id": mr.case_id,
                "scenario_id": mr.scenario_id,
                "regime": mr.regime,
                "seed": int(mr.seed),
                "method": mr.method,
                "method_label": mr.method_label,
                "task_index": k,
                "task_id": int(tr.task_id),
                "arrival_rel_s": float(tr.arrival_rel_s),
                "deadline_rel_s": deadline,
                "server": int(tr.server),
                "model_network_delay_s": model_delay,
                "ns3_network_delay_s": float(ns3_delay[k]),
                "delay_ratio_ns3_over_model": float(ns3_delay[k]) / max(model_delay, 1e-15),
                "model_completion_rel_s": float(tr.model_completion_rel_s),
                "ns3_completion_rel_s": comp,
                "model_latency_s": float(tr.model_completion_rel_s) - float(tr.arrival_rel_s),
                "ns3_latency_s": lat,
                "completion_delta_ns3_minus_model_s": comp - float(tr.model_completion_rel_s),
                "model_deadline_met": int(tr.model_deadline_met),
                "ns3_deadline_met": ns3_met,
                "unsafe_model_hit_ns3_miss": int(bool(tr.model_deadline_met) and not ns3_met),
            })

        case_rows.append({
            "case_id": mr.case_id,
            "scenario_id": mr.scenario_id,
            "regime": mr.regime,
            "seed": int(mr.seed),
            "method": mr.method,
            "method_label": mr.method_label,
            "model_objective": float(mr.model_objective),
            "decision_time_s": float(mr.decision_time_s),
            "ns3_mean_latency_s": float(np.mean(case_task_latencies)),
            "ns3_max_latency_s": float(np.max(case_task_latencies)),
            "ns3_deadline_misses": int(case_deadline_misses),
        })
        joined.insert(0, "case_id", mr.case_id)
        joined.insert(1, "method_label", mr.method_label)
        edge_rows.append(joined)

    if not task_rows:
        raise RuntimeError("No Phase-2 ns-3 outputs found")

    tasks_df = pd.DataFrame(task_rows)
    cases_df = pd.DataFrame(case_rows)
    tasks_df.to_csv(out / "phase2_task_rows.csv", index=False)
    cases_df.to_csv(out / "phase2_case_rows.csv", index=False)
    pd.concat(edge_rows, ignore_index=True).to_csv(out / "phase2_edge_joined_rows.csv", index=False)

    method_summary = []
    for method in METHOD_ORDER:
        sub = tasks_df[tasks_df.method_label == method]
        csub = cases_df[cases_df.method_label == method]
        if sub.empty:
            continue
        rho = float(spearmanr(sub.model_network_delay_s, sub.ns3_network_delay_s).statistic)
        method_summary.append({
            "method": method,
            "n_tasks": len(sub),
            "n_cases": len(csub),
            "ns3_mean_latency_s": float(sub.ns3_latency_s.mean()),
            "ns3_p95_latency_s": float(sub.ns3_latency_s.quantile(0.95)),
            "ns3_deadline_misses": int((1 - sub.ns3_deadline_met).sum()),
            "ns3_deadline_miss_pct": 100.0 * float((1 - sub.ns3_deadline_met).mean()),
            "spearman_model_vs_ns3_delay": rho,
            "median_ns3_over_model_delay": float(sub.delay_ratio_ns3_over_model.median()),
            "unsafe_model_hit_ns3_miss": int(sub.unsafe_model_hit_ns3_miss.sum()),
            "median_decision_time_ms": 1000.0 * float(csub.decision_time_s.median()),
            "mean_model_objective": float(csub.model_objective.mean()),
        })
    method_summary_df = pd.DataFrame(method_summary)
    method_summary_df.to_csv(out / "phase2_method_summary.csv", index=False)



    hc = cases_df[cases_df.method_label == "HARMONIC-COOP"][
        ["scenario_id", "ns3_mean_latency_s", "ns3_max_latency_s", "ns3_deadline_misses"]
    ].rename(columns={
        "ns3_mean_latency_s": "hc_mean_latency_s",
        "ns3_max_latency_s": "hc_max_latency_s",
        "ns3_deadline_misses": "hc_deadline_misses",
    })
    paired_rows = []
    for method in METHOD_ORDER[1:]:
        b = cases_df[cases_df.method_label == method].merge(hc, on="scenario_id", how="inner", validate="one_to_one")
        if len(b) != 30:
            raise RuntimeError(f"Expected 30 paired scenarios for {method}, got {len(b)}")
        b["mean_latency_improvement_pct"] = 100.0 * (
            b.ns3_mean_latency_s - b.hc_mean_latency_s
        ) / np.maximum(np.abs(b.ns3_mean_latency_s), 1e-15)
        b["max_latency_improvement_pct"] = 100.0 * (
            b.ns3_max_latency_s - b.hc_max_latency_s
        ) / np.maximum(np.abs(b.ns3_max_latency_s), 1e-15)
        wins = int((b.hc_mean_latency_s < b.ns3_mean_latency_s - 1e-12).sum())
        ties = int((np.abs(b.hc_mean_latency_s - b.ns3_mean_latency_s) <= 1e-12).sum())
        losses = len(b) - wins - ties
        paired_rows.append({
            "comparator": method,
            "n_scenarios": len(b),
            "mean_paired_mean_latency_improvement_pct": float(b.mean_latency_improvement_pct.mean()),
            "median_paired_mean_latency_improvement_pct": float(b.mean_latency_improvement_pct.median()),
            "mean_paired_max_latency_improvement_pct": float(b.max_latency_improvement_pct.mean()),
            "wins_ties_losses_mean_latency": f"{wins}/{ties}/{losses}",
            "hc_total_deadline_misses": int(b.hc_deadline_misses.sum()),
            "baseline_total_deadline_misses": int(b.ns3_deadline_misses.sum()),
        })
        b.to_csv(out / f"paired_{method.lower().replace('-', '_')}.csv", index=False)
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out / "phase2_paired_harmonic_comparison.csv", index=False)

    regime_summary = (
        tasks_df.groupby(["regime", "method_label"], as_index=False)
        .agg(
            n_tasks=("task_index", "size"),
            ns3_mean_latency_s=("ns3_latency_s", "mean"),
            ns3_p95_latency_s=("ns3_latency_s", lambda x: x.quantile(0.95)),
            ns3_deadline_misses=("ns3_deadline_met", lambda x: int((1 - x).sum())),
            unsafe_model_hit_ns3_miss=("unsafe_model_hit_ns3_miss", "sum"),
        )
    )
    regime_summary.to_csv(out / "phase2_regime_summary.csv", index=False)

    print("\nPHASE-2 METHOD SUMMARY")
    print(method_summary_df.to_string(index=False))
    print("\nPAIRED HARMONIC-COOP COMPARISON")
    print(paired_df.to_string(index=False))
    print("\nREGIME SUMMARY")
    print(regime_summary.to_string(index=False))


if __name__ == "__main__":
    main()

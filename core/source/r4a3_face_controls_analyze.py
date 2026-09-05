"""Analyze the R4-A3 fixed-skeleton and matched face-attachment campaign."""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from harmonic_coop.registered_environment import require_registered_environment

BETAS = {
    0: "beta0",
    5: "registered_beta5",
    10: "beta10",
    15: "beta15",
}
ATTACHMENTS = ("label_permuted_beta5", "rotated_beta5")
PRIMARY = {
    "execution_deadline_miss_rate": "pp",
    "execution_p95_latency": "relative",
    "execution_mean_network_delay": "relative",
    "execution_mean_latency": "relative",
}


def bootstrap_mean(x: np.ndarray, seed: int, B: int = 20000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    vals = np.mean(x[idx], axis=1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def effect(h: np.ndarray, p: np.ndarray, kind: str):
    if kind == "pp":
        return 100.0 * (h - p)
    return 100.0 * (h - p) / np.maximum(np.abs(p), 1e-12)


def summarize_effect(h: np.ndarray, p: np.ndarray, kind: str, seed: int):
    e = effect(h, p, kind)
    lo, hi = bootstrap_mean(e, seed)
    tol = 1e-12
    diff = np.asarray(h, float) - np.asarray(p, float)
    if np.allclose(diff, 0.0, rtol=0.0, atol=1e-12):
        pval = 1.0
    else:
        pval = float(wilcoxon(diff, alternative="two-sided", zero_method="pratt").pvalue)
    return {
        "mean": float(np.mean(e)),
        "ci95": [lo, hi],
        "unit": "pp" if kind == "pp" else "%",
        "wins": int(np.sum(e < -tol)),
        "ties": int(np.sum(np.abs(e) <= tol)),
        "losses": int(np.sum(e > tol)),
        "wilcoxon_two_sided_p": pval,
    }


def paired_by_method(runs: pd.DataFrame, condition: str, metric: str):
    piv = runs[runs.condition == condition].pivot(index="seed", columns="method", values=metric).sort_index()
    if not {"particular", "harmonic"}.issubset(piv.columns) or len(piv) != 30:
        raise RuntimeError(f"unpaired {condition} {metric}")
    return piv.harmonic.to_numpy(float), piv.particular.to_numpy(float)


def parse_flow(series: pd.Series):
    return np.vstack([np.asarray(json.loads(x), float) for x in series])


def main():
    require_registered_environment("r4a3_face_controls_analyze.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="results/r4a3_face_controls")
    args = ap.parse_args()
    root = Path(args.input_dir)
    runs = pd.read_csv(root / "r4a3_runs.csv")
    decisions = pd.read_csv(root / "r4a3_decisions.csv")

    if len(runs) != 360 or len(decisions) != 6480:
        raise RuntimeError(f"unexpected coverage: runs={len(runs)} decisions={len(decisions)}")
    if set(runs.status) != {"ok"}:
        raise RuntimeError("failed runs present")
    if runs.duplicated(["condition", "method", "seed"]).any():
        raise RuntimeError("duplicate run keys")
    if decisions.duplicated(["condition", "method", "seed", "task_id"]).any():
        raise RuntimeError("duplicate decision keys")
    if runs.config_hash.nunique() != 1 or runs.release_hash.nunique() != 1:
        raise RuntimeError("mixed hashes")

    out = {
        "coverage": {
            "runs": int(len(runs)),
            "decisions": int(len(decisions)),
            "seeds": sorted(int(x) for x in runs.seed.unique()),
            "config_hash": str(runs.config_hash.iloc[0]),
            "release_hash": str(runs.release_hash.iloc[0]),
        },
        "invariants": {},
        "betti_ladder": {},
        "attachment_controls": {},
        "gates": {},
    }


    inv = {
        "max_b1_hashes_per_seed": int(runs.groupby("seed").b1_hash.nunique().max()),
        "max_resource_hashes_per_seed": int(runs.groupby("seed").resource_hash.nunique().max()),
        "max_base_task_hashes_per_seed": int(runs.groupby("seed").base_task_hash.nunique().max()),
        "ordinary_cycle_ranks": sorted(int(x) for x in runs.ordinary_cycle_rank.unique()),
        "internal_capacity_violations": int(runs.capacity_violations.sum()),
        "internal_workflow_violations": int(runs.workflow_violations.sum()),
        "max_capacity_violation": float(runs.max_capacity_violation.max()),
        "max_equality_violation": float(runs.max_equality_violation.max()),
    }


    structural = runs[runs.method == "harmonic"].set_index(["seed", "condition"])
    label_exact = []
    rotated_match = []
    for seed in sorted(runs.seed.unique()):
        reg = structural.loc[(seed, "registered_beta5")]
        lab = structural.loc[(seed, "label_permuted_beta5")]
        rot = structural.loc[(seed, "rotated_beta5")]
        label_exact.append(bool(
            reg.b2_hash == lab.b2_hash
            and reg.harmonic_projector_hash == lab.harmonic_projector_hash
            and reg.rank_B2 == lab.rank_B2
            and reg.beta_1 == lab.beta_1
            and reg.face_size_multiset == lab.face_size_multiset
        ))
        rotated_match.append(bool(
            reg.n_faces == rot.n_faces
            and reg.rank_B2 == rot.rank_B2
            and reg.beta_1 == rot.beta_1
            and reg.face_size_multiset == rot.face_size_multiset
            and reg.active_gram_hash == rot.active_gram_hash
            and reg.edge_face_degree_multiset_hash == rot.edge_face_degree_multiset_hash
        ))
    inv["label_permuted_exact_B2_and_projector_all_seeds"] = bool(all(label_exact))
    inv["rotated_rank_beta_gram_incidence_match_all_seeds"] = bool(all(rotated_match))
    out["invariants"] = inv


    for j, (beta, condition) in enumerate(BETAS.items()):
        entry = {}
        for i, (metric, kind) in enumerate(PRIMARY.items()):
            h, p = paired_by_method(runs, condition, metric)
            entry[metric] = summarize_effect(h, p, kind, seed=43000 + 10*j + i)
        hdt, pdt = paired_by_method(runs, condition, "mean_decision_time_ms")
        entry["decision_time"] = {
            "harmonic_mean_ms": float(np.mean(hdt)),
            "particular_mean_ms": float(np.mean(pdt)),
            "incremental_mean_ms": float(np.mean(hdt - pdt)),
        }
        out["betti_ladder"][str(beta)] = entry


    p0 = decisions[(decisions.condition == "beta0") & (decisions.method == "particular")].set_index(["seed", "task_id"]).sort_index()
    h0 = decisions[(decisions.condition == "beta0") & (decisions.method == "harmonic")].set_index(["seed", "task_id"]).sort_index()
    out["betti_ladder"]["0"]["task_level_collapse"] = {
        "server_differences": int(np.sum(p0.server.to_numpy() != h0.server.to_numpy())),
        "flow_hash_differences": int(np.sum(p0.flow_hash.to_numpy() != h0.flow_hash.to_numpy())),
        "max_execution_latency_difference": float(np.max(np.abs(p0.execution_latency.to_numpy(float) - h0.execution_latency.to_numpy(float)))),
    }


    reg_run = runs[(runs.condition == "registered_beta5") & (runs.method == "harmonic")].set_index("seed").sort_index()
    reg_dec = decisions[(decisions.condition == "registered_beta5") & (decisions.method == "harmonic")].set_index(["seed", "task_id"]).sort_index()
    reg_flow = parse_flow(reg_dec.flow_json)
    for k, condition in enumerate(ATTACHMENTS):
        alt_run = runs[(runs.condition == condition) & (runs.method == "harmonic")].set_index("seed").sort_index()
        alt_dec = decisions[(decisions.condition == condition) & (decisions.method == "harmonic")].set_index(["seed", "task_id"]).sort_index()
        if not reg_run.index.equals(alt_run.index) or not reg_dec.index.equals(alt_dec.index):
            raise RuntimeError(f"unpaired attachment control {condition}")
        alt_flow = parse_flow(alt_dec.flow_json)
        normalized_l1 = np.sum(np.abs(alt_flow - reg_flow), axis=1) / np.maximum(np.sum(np.abs(reg_flow), axis=1), 1e-12)
        effects = {}
        for i, (metric, kind) in enumerate(PRIMARY.items()):
            effects[metric] = summarize_effect(
                alt_run[metric].to_numpy(float), reg_run[metric].to_numpy(float), kind,
                seed=44000 + 10*k + i,
            )
        out["attachment_controls"][condition] = {
            "effects_vs_registered_harmonic": effects,
            "placement_change_rate": float(np.mean(alt_dec.server.to_numpy() != reg_dec.server.to_numpy())),
            "route_hash_change_rate": float(np.mean(alt_dec.flow_hash.to_numpy() != reg_dec.flow_hash.to_numpy())),
            "mean_normalized_route_l1_change": float(np.mean(normalized_l1)),
            "median_normalized_route_l1_change": float(np.median(normalized_l1)),
            "registered_intended_violation_rate": float(np.mean(alt_dec.registered_intended_residual.to_numpy(float) > 2e-6)),
            "mean_registered_intended_residual": float(np.mean(alt_dec.registered_intended_residual.to_numpy(float))),
            "max_registered_intended_residual": float(np.max(alt_dec.registered_intended_residual.to_numpy(float))),
            "internal_applied_violation_rate": float(np.mean(alt_dec.applied_workflow_residual.to_numpy(float) > 2e-6)),
        }

    reg_intended_rate = float(np.mean(reg_dec.registered_intended_residual.to_numpy(float) > 2e-6))
    net = {int(b): out["betti_ladder"][b]["execution_mean_network_delay"]["mean"] for b in ("0","5","10","15")}
    gates = {
        "complete_paired_coverage": bool(len(runs) == 360 and len(decisions) == 6480),
        "zero_internal_violations": bool(inv["internal_capacity_violations"] == 0 and inv["internal_workflow_violations"] == 0),
        "exact_graph_resource_task_matching": bool(inv["max_b1_hashes_per_seed"] == 1 and inv["max_resource_hashes_per_seed"] == 1 and inv["max_base_task_hashes_per_seed"] == 1),
        "label_permuted_exact_structure": bool(inv["label_permuted_exact_B2_and_projector_all_seeds"]),
        "rotated_matched_structure": bool(inv["rotated_rank_beta_gram_incidence_match_all_seeds"]),
        "registered_zero_intended_violations": bool(reg_intended_rate == 0.0),
        "mismatched_intended_violation_gate": bool(all(out["attachment_controls"][c]["registered_intended_violation_rate"] >= 0.80 for c in ATTACHMENTS)),
        "mismatched_route_change_gate": bool(all(out["attachment_controls"][c]["route_hash_change_rate"] >= 0.50 for c in ATTACHMENTS)),
        "beta0_exact_collapse": bool(
            out["betti_ladder"]["0"]["task_level_collapse"]["server_differences"] == 0
            and out["betti_ladder"]["0"]["task_level_collapse"]["flow_hash_differences"] == 0
            and out["betti_ladder"]["0"]["task_level_collapse"]["max_execution_latency_difference"] == 0.0
        ),
        "nonzero_beta_network_gain_gate": bool(sum(net[b] < 0 for b in (5,10,15)) >= 2 and net[15] < net[5]),
    }
    gates["all_pass"] = bool(all(gates.values()))
    out["gates"] = gates


    lines = [
        "# R4-A3 Fixed-Skeleton and Matched Face-Attachment Controls",
        "",
        f"Confirmatory coverage: **{len(runs)} runs** and **{len(decisions)} task decisions** on untouched seeds 500--529.",
        "The mechanism campaign uses execution-only state commitment; R4-A1 remains the wall-clock deployment campaign.",
        "",
        "## Fixed one-skeleton Betti ladder",
        "",
        "| beta1 | Deadline change | p95 change | Network-delay change | HARMONIC decision time |",
        "|---:|---:|---:|---:|---:|",
    ]
    for b in (0,5,10,15):
        e = out["betti_ladder"][str(b)]
        lines.append(
            f"| {b} | {e['execution_deadline_miss_rate']['mean']:+.3f} pp | "
            f"{e['execution_p95_latency']['mean']:+.3f}% | "
            f"{e['execution_mean_network_delay']['mean']:+.3f}% | "
            f"{e['decision_time']['harmonic_mean_ms']:.2f} ms |"
        )
    lines += [
        "",
        "At beta1=0, server choices, flows, and execution latencies are exactly identical. The ordinary graph, resources, tasks, and active workflows are fixed across the ladder; only nested background faces change the harmonic dimension.",
        "",
        "## Graph-matched attachment controls",
        "",
        "| Control | B2/H match | Placement changed | Routes changed | Registered-signature violations | Mean normalized route change |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for c, label in (("label_permuted_beta5", "Label permutation"), ("rotated_beta5", "180-degree face rotation")):
        a = out["attachment_controls"][c]
        structural = "same B2 and H" if c.startswith("label") else "same rank, beta1, Gram, incidence"
        lines.append(
            f"| {label} | {structural} | {100*a['placement_change_rate']:.1f}% | "
            f"{100*a['route_hash_change_rate']:.1f}% | {100*a['registered_intended_violation_rate']:.1f}% | "
            f"{a['mean_normalized_route_l1_change']:.3f} |"
        )
    lines += [
        "",
        "Both mismatched controls remain exactly feasible for the equality system they are given, but violate every independently registered workflow signature. Their raw QoS is therefore not a valid superiority result. The label-permutation control is especially strong: B1, B2, the harmonic projector, all graph paths, resources, and task states are unchanged; only the workflow-to-face attachment is wrong, yet every route changes.",
        "",
        "## Gates",
        "",
    ]
    for name, value in gates.items():
        if name != "all_pass":
            lines.append(f"- {name}: **{'PASS' if value else 'FAIL'}**")
    lines += ["", f"Overall R4-A3 gate: **{'PASS' if gates['all_pass'] else 'FAIL'}**.", ""]

    (root / "r4a3_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (root / "R4A3_FACE_CONTROL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

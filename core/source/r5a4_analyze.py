"""Create audit-ready summaries for the frozen R5-A4 mechanism campaign."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from harmonic_coop.registered_environment import require_registered_environment

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "r5a4"


def paired_frame(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    p = df[df.method == "particular"].set_index(keys)
    h = df[df.method == "harmonic"].set_index(keys)
    common = p.index.intersection(h.index)
    p = p.loc[common].sort_index()
    h = h.loc[common].sort_index()
    out = pd.DataFrame(index=common).reset_index()
    for col in ["miss", "p95", "mean", "network_delay", "score", "decision_ms"]:
        if col in df:
            out[f"p_{col}"] = p[col].to_numpy()
            out[f"h_{col}"] = h[col].to_numpy()
            if col == "miss":
                out[f"delta_{col}_pp"] = 100.0 * (h[col].to_numpy() - p[col].to_numpy())
            else:
                out[f"delta_{col}_pct"] = 100.0 * (h[col].to_numpy() - p[col].to_numpy()) / np.maximum(np.abs(p[col].to_numpy()), 1e-12)
    out["placement_changed"] = (h["placement_signature"].to_numpy() != p["placement_signature"].to_numpy()).astype(int)
    out["flow_changed"] = (h["flow_signature"].to_numpy() != p["flow_signature"].to_numpy()).astype(int)
    batch_changes = []
    for ps, hs in zip(p["placement_signature"], h["placement_signature"]):
        def parse(x):
            try:
                return json.loads(x)
            except Exception:
                return ast.literal_eval(x)
        a, b = parse(ps), parse(hs)
        batch_changes.append(float(np.mean([x != y for x, y in zip(a, b)])))
    out["batch_action_change_rate"] = batch_changes
    if "mean_shortlist_size" in h:
        out["mean_shortlist_size"] = h["mean_shortlist_size"].to_numpy()
        out["fraction_shortlist3"] = h["fraction_shortlist3"].to_numpy()
    if "capacity_violations" in df:
        out["capacity_violations"] = h["capacity_violations"].to_numpy()
        out["workflow_violations"] = h["workflow_violations"].to_numpy()
    return out


def summarize_pair_groups(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    keys = group_cols + ["seed"]
    pairs = paired_frame(df, keys)
    rows = []
    for group, g in pairs.groupby(group_cols, dropna=False):
        if not isinstance(group, tuple):
            group = (group,)
        row = dict(zip(group_cols, group))
        row.update({
            "n_pairs": len(g),
            "miss_change_pp": g.get("delta_miss_pp", pd.Series(dtype=float)).mean(),
            "p95_change_pct": g["delta_p95_pct"].mean(),
            "mean_change_pct": g["delta_mean_pct"].mean(),
            "network_delay_change_pct": g["delta_network_delay_pct"].mean(),
            "score_change_pct": g["delta_score_pct"].mean(),
            "decision_time_change_pct": g["delta_decision_ms_pct"].mean(),
            "run_placement_change_rate": g["placement_changed"].mean(),
            "batch_action_change_rate": g["batch_action_change_rate"].mean(),
            "route_change_rate": g["flow_changed"].mean(),
            "mean_shortlist_size": g.get("mean_shortlist_size", pd.Series([np.nan])).mean(),
            "fraction_shortlist3": g.get("fraction_shortlist3", pd.Series([np.nan])).mean(),
            "capacity_violations": int(g.get("capacity_violations", pd.Series([0])).sum()),
            "workflow_violations": int(g.get("workflow_violations", pd.Series([0])).sum()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mean_ci(x: np.ndarray, seed: int = 0, reps: int = 10000) -> tuple[float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = np.mean(x[rng.integers(0, len(x), size=(reps, len(x)))], axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def wallclock_summary() -> pd.DataFrame:
    rows = []
    for scale in ["N30", "N60"]:
        d = pd.read_csv(OUT / f"wallclock_adaptive_{scale}.csv")
        p = d[d.method == "particular"].set_index("seed").sort_index()
        h = d[d.method == "harmonic"].set_index("seed").sort_index()
        row = {"scale": scale, "n_pairs": len(p)}
        metrics = {
            "wall_miss_pp": 100.0 * (h.wall_miss - p.wall_miss),
            "wall_p95_pct": 100.0 * (h.wall_p95 - p.wall_p95) / p.wall_p95.abs(),
            "wall_mean_pct": 100.0 * (h.wall_mean - p.wall_mean) / p.wall_mean.abs(),
            "execution_miss_pp": 100.0 * (h.execution_miss - p.execution_miss),
            "execution_p95_pct": 100.0 * (h.execution_p95 - p.execution_p95) / p.execution_p95.abs(),
            "network_delay_pct": 100.0 * (h.network_delay - p.network_delay) / p.network_delay.abs(),
            "score_pct": 100.0 * (h.score - p.score) / p.score.abs(),
            "decision_time_pct": 100.0 * (h.decision_ms - p.decision_ms) / p.decision_ms.abs(),
        }
        for i, (name, vals) in enumerate(metrics.items()):
            vals = vals.to_numpy(float)
            lo, hi = bootstrap_mean_ci(vals, seed=500 + i + (0 if scale == "N30" else 50))
            row[name] = float(vals.mean())
            row[name + "_ci_low"] = lo
            row[name + "_ci_high"] = hi
        row.update({
            "particular_decision_ms_mean": float(p.decision_ms.mean()),
            "harmonic_decision_ms_mean": float(h.decision_ms.mean()),
            "wall_p95_wins": int((h.wall_p95 < p.wall_p95).sum()),
            "wall_p95_ties": int(np.isclose(h.wall_p95, p.wall_p95, atol=1e-12).sum()),
            "wall_p95_losses": int((h.wall_p95 > p.wall_p95).sum()),
            "mean_shortlist_size": float(h.mean_shortlist_size.mean()),
            "fraction_shortlist3": float(h.fraction_shortlist3.mean()),
            "capacity_violations": int(h.capacity_violations.sum()),
            "workflow_violations": int(h.workflow_violations.sum()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def coordinate_summary() -> pd.DataFrame:
    d = pd.read_csv(OUT / "coordinate_controls.csv")
    rows = []
    for scale, g in d.groupby("scale"):
        h = g[g.coordinate_basis == "harmonic"].set_index("seed").sort_index()
        for basis in ["generic_rotated", "graph_cycle_constrained"]:
            b = g[g.coordinate_basis == basis].set_index("seed").sort_index()
            rows.append({
                "scale": scale,
                "coordinate_basis": basis,
                "n_pairs": len(h),
                "placement_identity_rate": float((h.placement_signature == b.placement_signature).mean()),
                "max_relative_score_gap": float(np.max(np.abs(b.score - h.score) / np.maximum(np.abs(h.score), 1e-12))),
                "max_absolute_p95_gap": float(np.max(np.abs(b.p95 - h.p95))),
                "max_projector_gap": float(b.projector_gap_to_harmonic.max()),
                "max_capacity_violation": float(b.max_capacity_violation.max()),
                "max_equality_violation": float(b.max_equality_violation.max()),
            })
    return pd.DataFrame(rows)


def matched_screen_summary() -> pd.DataFrame:
    rows = []
    for regime in ["nominal", "tight", "very_tight_loaded"]:
        d = pd.read_csv(OUT / f"matched_screen_audit_{regime}.csv")
        rows.append({
            "regime": regime,
            "n_instances": len(d),
            "topology_exact_hit_rate": float(d.topology_hit.mean()),
            "graph_exact_hit_rate": float(d.graph_hit.mean()),
            "topology_mean_gap_pct": float(100 * d.topology_gap.mean()),
            "graph_mean_gap_pct": float(100 * d.graph_gap.mean()),
            "graph_worst_gap_pct": float(100 * d.graph_gap.max()),
            "screen_action_change_rate": float(d.screen_action_changed.mean()),
            "max_topology_capacity_violation": float(d.topology_capacity_violation.max()),
            "max_topology_equality_violation": float(d.topology_equality_violation.max()),
        })
    return pd.DataFrame(rows)


def adaptive_summary() -> dict:
    old = pd.read_csv(ROOT / "results/r5a2/shortlist_audit/r5a2_shortlist_instances.csv")
    old2 = old[old.shortlist_size == 2]
    dev = pd.concat([pd.read_csv(OUT / f"adaptive_shortlist_audit_960_{r}.csv") for r in ["nominal", "tight", "very_tight_loaded"]], ignore_index=True)
    fresh_dir = OUT / "adaptive_validation_980"
    fresh = pd.concat([pd.read_csv(fresh_dir / f"adaptive_shortlist_audit_{r}.csv") for r in ["nominal", "tight", "very_tight_loaded"]], ignore_index=True)
    return {
        "old_r5a2_instances": int(len(old2)),
        "old_r5a2_exact_recovery": int(old2.global_hit.sum()),
        "development_instances": int(len(dev)),
        "development_adaptive_recovery": int(dev.adaptive_hit.sum()),
        "development_engine_identity": int(dev.actual_matches_adaptive.sum()),
        "fresh_validation_instances": int(len(fresh)),
        "fresh_validation_adaptive_recovery": int(fresh.adaptive_hit.sum()),
        "fresh_validation_engine_identity": int(fresh.actual_matches_adaptive.sum()),
        "combined_instances": int(len(old2) + len(dev) + len(fresh)),
        "combined_exact_recovery": int(old2.global_hit.sum() + dev.adaptive_hit.sum() + fresh.adaptive_hit.sum()),
        "max_observed_exact_screen_rank": int(max(old2.exact_screen_rank.max(), dev.exact_screen_rank.max(), fresh.exact_screen_rank.max())),
        "max_rank3_relative_screen_gap": float(pd.concat([dev, fresh]).loc[lambda x: x.exact_screen_rank == 3, "exact_screen_relative_gap"].max()),
        "max_capacity_violation": float(max(dev.actual_capacity_violation.max(), fresh.actual_capacity_violation.max(), old2.selected_capacity_violation.max())),
        "max_equality_violation": float(max(dev.actual_equality_violation.max(), fresh.actual_equality_violation.max(), old2.selected_equality_violation.max())),
    }


def main() -> None:
    require_registered_environment("r5a4_analyze.py")
    excitation = summarize_pair_groups(pd.read_csv(OUT / "excitation_sweep.csv"), ["scale", "control_fraction"])
    overlap = summarize_pair_groups(pd.read_csv(OUT / "active_face_overlap_sweep.csv"), ["scale", "overlap_level", "shared_edge_score"])
    pressure = summarize_pair_groups(pd.read_csv(OUT / "capacity_backlog_map.csv"), ["capacity_scale", "initial_backlog_s"])
    coords = coordinate_summary()
    matched = matched_screen_summary()
    wall = wallclock_summary()
    adaptive = adaptive_summary()

    excitation.to_csv(OUT / "excitation_effects_summary.csv", index=False)
    overlap.to_csv(OUT / "overlap_effects_summary.csv", index=False)
    pressure.to_csv(OUT / "pressure_effects_summary.csv", index=False)
    coords.to_csv(OUT / "coordinate_control_summary.csv", index=False)
    matched.to_csv(OUT / "matched_screen_summary.csv", index=False)
    wall.to_csv(OUT / "wallclock_summary.csv", index=False)

    summary = {
        "stage": "R5-A4",
        "policy": {
            "search": "complete all-server feasibility-aware screen",
            "minimum_exact_refinements": 2,
            "maximum_exact_refinements": 3,
            "third_refinement_relative_screen_gap": 0.02,
        },
        "adaptive_exact_audit": adaptive,
        "coordinate_controls": coords.to_dict(orient="records"),
        "matched_screen": matched.to_dict(orient="records"),
        "wallclock": wall.to_dict(orient="records"),
        "global_feasibility": {
            "capacity_violations": int(excitation.capacity_violations.sum() + overlap.capacity_violations.sum() + pressure.capacity_violations.sum() + wall.capacity_violations.sum()),
            "workflow_violations": int(excitation.workflow_violations.sum() + overlap.workflow_violations.sum() + pressure.workflow_violations.sum() + wall.workflow_violations.sum()),
        },
        "claim_boundaries": [
            "Coordinate systems spanning the same feasible subspace produce the same decisions; novelty is not algebraic basis superiority.",
            "Benefits are not monotone in signature magnitude or face overlap.",
            "Persistent communication pressure is the clearest benefit amplifier.",
            "Alibaba and SWaT evidence is trace-driven simulation, not physical network reconstruction or deployment.",
        ],
    }
    (OUT / "r5a4_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

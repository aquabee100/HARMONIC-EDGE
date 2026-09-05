from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from harmonic_coop.registered_environment import require_registered_environment


def bootstrap_ci(x: np.ndarray, seed: int = 20260727, B: int = 10000) -> list[float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = np.mean(x[rng.integers(0, n, size=(B, n))], axis=1)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def effect(h: pd.Series, p: pd.Series, percentage_point: bool = False) -> np.ndarray:
    h, p = h.align(p, join="inner")
    if percentage_point:
        return (h.to_numpy(float) - p.to_numpy(float))
    return (h.to_numpy(float) - p.to_numpy(float)) / np.maximum(np.abs(p.to_numpy(float)), 1e-12)


def main() -> None:
    require_registered_environment("r5a2_analyze.py")
    base = Path("results/r5a2")
    shortlist = json.loads((base / "shortlist_audit/r5a2_shortlist_summary.json").read_text())
    selected = int(shortlist["smallest_passing_shortlist"])

    execution = pd.read_csv(base / "main_scale_execution.csv")
    exec_rows = []
    for scale in ("N30", "N60"):
        d = execution[execution.scale == scale]
        p = d[d.method == "particular"].set_index("seed")
        for L in (1, 2, 4, 8, 16):
            h = d[(d.method == "harmonic") & (d.shortlist_size == L)].set_index("seed")
            row = {"scale": scale, "shortlist_size": L, "n": len(h)}
            for col in ("miss", "p95", "mean", "network_delay", "realised_score", "decision_ms"):
                e = effect(h[col], p[col], percentage_point=col == "miss")
                row[f"{col}_harmonic_mean"] = float(h[col].mean())
                row[f"{col}_particular_mean"] = float(p.loc[h.index, col].mean())
                row[f"{col}_effect"] = float(np.mean(e))
                row[f"{col}_effect_ci"] = bootstrap_ci(e, seed=20260727 + L)
            exec_rows.append(row)

    wall = pd.read_csv(base / "wallclock_selected_L2.csv")
    wall_rows = []
    for scale in ("N30", "N60"):
        d = wall[wall.scale == scale]
        p = d[d.method == "particular"].set_index("seed").sort_index()
        h = d[d.method == "harmonic"].set_index("seed").sort_index()
        row = {"scale": scale, "shortlist_size": selected, "n": len(h)}
        for col in ("miss", "p95", "mean", "network_delay", "realised_score", "decision_ms"):
            e = effect(h[col], p[col], percentage_point=col == "miss")
            row[f"{col}_harmonic_mean"] = float(h[col].mean())
            row[f"{col}_particular_mean"] = float(p[col].mean())
            row[f"{col}_effect"] = float(np.mean(e))
            row[f"{col}_effect_ci"] = bootstrap_ci(e, seed=20260827)
        row["p95_win_tie_loss"] = [
            int((h.p95 < p.p95 - 1e-12).sum()),
            int(np.isclose(h.p95, p.p95, rtol=0, atol=1e-12).sum()),
            int((h.p95 > p.p95 + 1e-12).sum()),
        ]
        row["score_win_tie_loss"] = [
            int((h.realised_score < p.realised_score - 1e-12).sum()),
            int(np.isclose(h.realised_score, p.realised_score, rtol=0, atol=1e-12).sum()),
            int((h.realised_score > p.realised_score + 1e-12).sum()),
        ]
        row["gates"] = {
            "zero_violations": int(h.capacity_violations.sum() + h.workflow_violations.sum()) == 0,
            "mean_wall_score_no_worse": row["realised_score_harmonic_mean"] <= row["realised_score_particular_mean"],
            "wall_p95_not_worse_over_0_25pct": row["p95_effect"] <= 0.0025,
        }
        row["passed"] = all(row["gates"].values())
        wall_rows.append(row)

    l2_vs_l16 = {}
    for scale in ("N30", "N60"):
        d = execution[(execution.scale == scale) & (execution.method == "harmonic")]
        a = d[d.shortlist_size == selected].set_index("seed")
        b = d[d.shortlist_size == 16].set_index("seed")
        l2_vs_l16[scale] = {
            "mean_paired_score_change": float(np.mean(effect(a.realised_score, b.realised_score))),
            "mean_paired_p95_change": float(np.mean(effect(a.p95, b.p95))),
            "selected_decision_ms": float(a.decision_ms.mean()),
            "L16_decision_ms": float(b.decision_ms.mean()),
            "identical_score_seeds": int(np.isclose(a.realised_score, b.realised_score, rtol=1e-10, atol=1e-9).sum()),
            "n": len(a),
        }

    report = {
        "stage": "R5-A2",
        "selected_shortlist_size": selected,
        "selection_basis": shortlist["aggregate"][str(selected)],
        "execution_development": exec_rows,
        "selected_wallclock": wall_rows,
        "selected_vs_L16": l2_vs_l16,
        "all_wallclock_gates_passed": all(x["passed"] for x in wall_rows),
        "total_violations_execution": int(execution.capacity_violations.sum() + execution.workflow_violations.sum()),
        "total_violations_wallclock": int(wall.capacity_violations.sum() + wall.workflow_violations.sum()),
    }
    (base / "r5a2_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(exec_rows).to_csv(base / "r5a2_execution_summary.csv", index=False)
    pd.DataFrame(wall_rows).to_csv(base / "r5a2_wallclock_summary.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

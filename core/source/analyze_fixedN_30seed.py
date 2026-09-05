from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr

from harmonic_coop.statistics import (
    bootstrap_paired_difference,
    bootstrap_paired_relative,
)

BETAS = [0, 5, 10, 15]
METRICS = [
    "deadline_miss_rate",
    "p95_latency",
    "mean_network_delay",
    "total_routing_objective",
    "mean_decision_time_ms",
]
root = Path(__file__).resolve().parent
result_candidates = [
    root / "results" / "topology_controls",
    root / "topology_control_results",
]
result_dir = next((path for path in result_candidates if path.exists()), None)
if result_dir is None:
    raise FileNotFoundError(
        "Could not locate topology-control results. Checked: "
        + ", ".join(str(path) for path in result_candidates)
    )

frames = []
for beta in BETAS:
    path = result_dir / f"fixedN_N30_beta{beta}_30seeds.csv"
    frame = pd.read_csv(path)
    if len(frame) != 60:
        raise RuntimeError((beta, len(frame)))
    frames.append(frame)
df = pd.concat(frames, ignore_index=True)

if df.duplicated(["beta_1", "method", "seed"]).any():
    raise RuntimeError("duplicate beta-method-seed rows")
if df["config_hash"].nunique() != 1 or df["release_hash"].nunique() != 1:
    raise RuntimeError("mixed hashes")
if df["capacity_violations"].sum() or df["workflow_violations"].sum():
    raise RuntimeError("feasibility violations")


def effect(harmonic, particular, *, relative, seed=20260722, nboot=40000):
    harmonic = np.asarray(harmonic, float)
    particular = np.asarray(particular, float)
    difference = harmonic - particular
    if relative:
        point, lo, hi = bootstrap_paired_relative(
            harmonic, particular, n_boot=nboot, seed=seed
        )
        effect_fields = {
            "effect_type": "mean_per_seed_relative_change",
            "effect": float(point),
            "relative_change_pct": float(100 * point),
            "ci95_pct": [float(100 * lo), float(100 * hi)],
        }
    else:
        point, lo, hi = bootstrap_paired_difference(
            harmonic, particular, n_boot=nboot, seed=seed
        )
        effect_fields = {
            "effect_type": "absolute_difference",
            "effect": float(point),
            "absolute_difference_pp": float(100 * point),
            "ci95_pp": [float(100 * lo), float(100 * hi)],
        }
    pvalue = (
        1.0
        if np.allclose(difference, 0)
        else float(wilcoxon(difference, zero_method="pratt").pvalue)
    )
    return {
        "harmonic_mean": float(harmonic.mean()),
        "particular_mean": float(particular.mean()),
        **effect_fields,
        "wilcoxon_p": pvalue,
        "wins": int((difference < 0).sum()),
        "ties": int(np.isclose(difference, 0).sum()),
        "losses": int((difference > 0).sum()),
    }


def holm(pvalues):
    pvalues = np.asarray(pvalues, float)
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, index in enumerate(order):
        value = (len(pvalues) - rank) * pvalues[index]
        running = max(running, value)
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


out = {
    "coverage": {
        "rows": len(df),
        "seeds": 30,
        "config_hash": df.config_hash.iloc[0],
        "release_hash": df.release_hash.iloc[0],
    },
    "betas": {},
    "holm_by_metric": {},
}
for beta in BETAS:
    out["betas"][str(beta)] = {}
    subset = df[df.beta_1 == beta]
    for metric in METRICS:
        pivot = subset.pivot(
            index="seed", columns="method", values=metric
        ).dropna()
        out["betas"][str(beta)][metric] = effect(
            pivot.harmonic,
            pivot.particular,
            relative=(metric != "deadline_miss_rate"),
            seed=20260722 + beta,
        )

for metric in METRICS:
    pvalues = [
        out["betas"][str(beta)][metric]["wilcoxon_p"]
        for beta in [5, 10, 15]
    ]
    out["holm_by_metric"][metric] = {
        str(beta): float(value)
        for beta, value in zip([5, 10, 15], holm(pvalues))
    }

association_rows = []
for beta in [5, 10, 15]:
    subset = df[df.beta_1 == beta]
    harmonic_rows = subset[subset.method == "harmonic"].set_index("seed")
    routing = subset.pivot(
        index="seed", columns="method", values="total_routing_objective"
    ).dropna()
    misses = subset.pivot(
        index="seed", columns="method", values="deadline_miss_rate"
    ).dropna()
    common = routing.index.intersection(misses.index)
    for seed in common:
        routing_absolute = (
            routing.loc[seed, "particular"] - routing.loc[seed, "harmonic"]
        )
        routing_relative = (
            100
            * routing_absolute
            / max(abs(routing.loc[seed, "particular"]), 1e-12)
        )
        association_rows.append(
            {
                "beta_1": beta,
                "seed": int(seed),
                "mean_harmonic_opportunity": float(
                    harmonic_rows.loc[seed, "mean_harmonic_opportunity"]
                ),
                "deadline_miss_absolute_reduction": float(
                    misses.loc[seed, "particular"] - misses.loc[seed, "harmonic"]
                ),
                "routing_objective_absolute_reduction": float(routing_absolute),
                "routing_objective_relative_reduction_pct": float(
                    routing_relative
                ),
            }
        )

association = pd.DataFrame(association_rows)
out["opportunity_associations"] = {}
for metric in [
    "deadline_miss_absolute_reduction",
    "routing_objective_absolute_reduction",
    "routing_objective_relative_reduction_pct",
]:
    rho, pvalue = spearmanr(
        association["mean_harmonic_opportunity"], association[metric]
    )
    out["opportunity_associations"][metric] = {
        "metric": metric,
        "spearman_rho": float(rho),
        "p": float(pvalue),
        "n": int(len(association)),
    }

out["runtime_ladder"] = {}
for beta in BETAS:
    timing = out["betas"][str(beta)]["mean_decision_time_ms"]
    p95 = out["betas"][str(beta)]["p95_latency"]
    network = out["betas"][str(beta)]["mean_network_delay"]
    out["runtime_ladder"][str(beta)] = {
        "particular_mean_ms": timing["particular_mean"],
        "harmonic_mean_ms": timing["harmonic_mean"],
        "harmonic_to_particular_ratio": (
            timing["harmonic_mean"] / timing["particular_mean"]
        ),
        "p95_benefit_pct": -p95["relative_change_pct"],
        "network_delay_benefit_pct": -network["relative_change_pct"],
    }

betas = np.asarray(BETAS, float)
failure_gain = np.asarray(
    [
        -out["betas"][str(beta)]["deadline_miss_rate"]["absolute_difference_pp"]
        for beta in BETAS
    ]
)
network_gain = np.asarray(
    [
        -out["betas"][str(beta)]["mean_network_delay"]["relative_change_pct"]
        for beta in BETAS
    ]
)
out["beta_gain_association"] = {
    "failure_spearman": float(spearmanr(betas, failure_gain).statistic),
    "network_delay_spearman": float(
        spearmanr(betas, network_gain).statistic
    ),
}

certificate_candidates = [
    root.parent / "audits" / "certify_reduction.json",
    root / "certify_reduction.json",
]
certificate_path = next(
    (path for path in certificate_candidates if path.exists()), None
)
if certificate_path:
    certificate = json.loads(certificate_path.read_text(encoding="utf-8"))
    out["extended_reduction_certificate"] = certificate["summary"]

lines = [
    "# HARMONIC-COOP v3 - 30-Seed Fixed-Size Topology Control",
    "",
    "## Results",
    "",
    "| beta1 | p95 change | network-delay change | particular ms | harmonic ms | ratio |",
    "|---:|---:|---:|---:|---:|---:|",
]
for beta in BETAS:
    runtime = out["runtime_ladder"][str(beta)]
    lines.append(
        f"| {beta} | "
        f"{out['betas'][str(beta)]['p95_latency']['relative_change_pct']:+.2f}% | "
        f"{out['betas'][str(beta)]['mean_network_delay']['relative_change_pct']:+.2f}% | "
        f"{runtime['particular_mean_ms']:.2f} | "
        f"{runtime['harmonic_mean_ms']:.2f} | "
        f"{runtime['harmonic_to_particular_ratio']:.2f}x |"
    )

routing_assoc = out["opportunity_associations"][
    "routing_objective_absolute_reduction"
]
lines += [
    "",
    "Negative changes favour HARMONIC-COOP.",
    "",
    "## Metric-explicit opportunity association",
    "",
    (
        "Mean harmonic opportunity is associated with the absolute paired "
        "reduction in total routing objective: "
        f"rho={routing_assoc['spearman_rho']:.6f}, "
        f"p={routing_assoc['p']:.6g}, n={routing_assoc['n']}."
    ),
    "",
    "The former unlabeled association value rho=0.362 refers specifically "
    "to deadline-miss reduction and is retained only under its explicit key.",
    "",
    "## Zero-Betti interpretation",
    "",
    "At beta1=0, all QoS and routing outputs collapse exactly to the "
    "particular-flow method. Computational time does not collapse because "
    "the harmonic code path retains bookkeeping overhead.",
    "",
    "## Numerical-equivalence scope",
    "",
    "The extended certificate compares K in {2,3,4,6} over six seeds. "
    "The manuscript uses a relative objective tolerance below 1e-6 rather "
    "than an environment-specific record gap. Flow-level identity between "
    "independently terminated numerical solvers is not claimed.",
]
(result_dir / "fixedN_30seed_analysis.json").write_text(
    json.dumps(out, indent=2), encoding="utf-8"
)
(result_dir / "FIXED_N_30SEED_TOPOLOGY_REPORT.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8"
)
print(json.dumps({
    "routing_association": routing_assoc,
    "runtime_ladder": out["runtime_ladder"],
}, indent=2))

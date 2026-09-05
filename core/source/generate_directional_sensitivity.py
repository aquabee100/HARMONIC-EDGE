"""Generate directional and sensitivity evidence for the final manuscript."""
from __future__ import annotations

from pathlib import Path
import io
import json
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from harmonic_coop.registered_environment import require_registered_environment

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
AUDITS = ROOT.parent / "audits"
AUDITS.mkdir(exist_ok=True)
METRICS = {
    "deadline_miss_rate": False,
    "p95_latency": True,
    "mean_network_delay": True,
}


def read_zip_csv(path: Path, filename: str) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        return pd.read_csv(io.BytesIO(archive.read(filename)))


def paired(df, metric, index_columns, relative):
    pivot = df.pivot(
        index=index_columns, columns="method", values=metric
    ).dropna()
    effect = pivot["harmonic"] - pivot["particular"]
    if relative:
        effect = (
            100
            * effect
            / np.maximum(np.abs(pivot["particular"]), 1e-12)
        )
    return effect


def directional_record(campaign, cell, metric, values, relative):
    values = np.asarray(values, float)
    tolerance = 1e-12
    worst = float(np.max(values))
    return {
        "campaign": campaign,
        "cell": cell,
        "metric": metric,
        "effect_unit": "relative_percent" if relative else "rate_difference",
        "wins": int((values < -tolerance).sum()),
        "ties": int((np.abs(values) <= tolerance).sum()),
        "losses": int((values > tolerance).sum()),
        "worst_regression": worst,
        "worst_regression_display": (
            100 * worst if not relative else worst
        ),
        "worst_regression_display_unit": (
            "percentage_points" if not relative else "percent"
        ),
    }


def holm(pvalues):
    values = np.asarray(pvalues, float)
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (len(values) - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def blocked_sign_flip(
    df,
    metric,
    relative,
    group_columns,
    n_permutations=200000,
    seed=20260725,
):
    pivot = df.pivot(
        index=group_columns + ["seed"],
        columns="method",
        values=metric,
    ).dropna()
    differences = pivot["harmonic"] - pivot["particular"]
    if relative:
        differences = (
            100
            * differences
            / np.maximum(np.abs(pivot["particular"]), 1e-12)
        )
    table = differences.reset_index(name="effect")
    values = table["effect"].to_numpy(float)
    groups = [
        indices.to_numpy()
        for _, indices in table.groupby(group_columns).groups.items()
    ]
    observed = float(np.mean([values[index].mean() for index in groups]))

    rng = np.random.default_rng(seed)
    count = 0
    completed = 0
    chunk = 5000
    while completed < n_permutations:
        size = min(chunk, n_permutations - completed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(size, len(values)))
        simulated = signs * values
        statistics = np.zeros(size)
        for index in groups:
            statistics += simulated[:, index].mean(axis=1)
        statistics /= len(groups)
        count += int(np.sum(statistics <= observed + 1e-15))
        completed += size
    p_value = float((count + 1) / (n_permutations + 1))
    floor = 1.0 / (n_permutations + 1)
    resolution_limited = count == 0
    return {
        "statistic_equal_weight_cell_mean": observed,
        "alternative": "harmonic_lower",
        "permutations": n_permutations,
        "seed": seed,
        "exceedances": count,
        "p": p_value,
        "p_resolution_floor": floor,
        "resolution_limited": resolution_limited,
        "p_display": (
            f"< {floor:.1e}" if resolution_limited else f"{p_value:.3e}"
        ),
        "p_interpretation": (
            "No permutation reached the observed statistic, so the reported "
            "value is the attainable floor 1/(B+1) and must be cited as an "
            "upper bound, not as a point estimate."
            if resolution_limited
            else "Estimated from permutations that reached the observed statistic."
        ),
    }


def main():
    require_registered_environment("generate_directional_sensitivity.py")
    robustness = pd.read_csv(RESULTS / "stage5b_robustness_480runs.csv")
    alibaba_zip = RESULTS / "stage5c_alibaba_confirmatory.zip"
    swat_zip = RESULTS / "stage5d_swat_confirmatory.zip"
    datasets = {
        ("Alibaba", "N30"): read_zip_csv(
            alibaba_zip, "stage5c_N30_payload_1p0.csv"
        ),
        ("Alibaba", "N60"): read_zip_csv(
            alibaba_zip, "stage5c_N60_payload_1p0.csv"
        ),
        ("SWaT", "N30"): read_zip_csv(swat_zip, "stage5d_N30.csv"),
        ("SWaT", "N60"): read_zip_csv(swat_zip, "stage5d_N60.csv"),
    }

    records = []
    for metric, relative in METRICS.items():
        values = paired(
            robustness,
            metric,
            ["scale", "scenario", "seed"],
            relative,
        )
        records.append(
            directional_record(
                "Robustness", "pooled", metric, values, relative
            )
        )

    for (scale, scenario), group in robustness.groupby(
        ["scale", "scenario"]
    ):
        cell = f"{scale}:{scenario}"
        for metric, relative in METRICS.items():
            values = paired(group, metric, ["seed"], relative)
            records.append(
                directional_record(
                    "Robustness", cell, metric, values, relative
                )
            )

    for (campaign, scale), frame in datasets.items():
        for metric, relative in METRICS.items():
            values = paired(frame, metric, ["seed"], relative)
            records.append(
                directional_record(
                    campaign, scale, metric, values, relative
                )
            )

    counts = pd.DataFrame(records)
    counts.to_csv(AUDITS / "DIRECTIONAL_COUNTS.csv", index=False)

    deadline = paired(
        robustness,
        "deadline_miss_rate",
        ["scale", "scenario", "seed"],
        False,
    ).to_numpy(float)
    nonzero = deadline[np.abs(deadline) > 1e-12]
    wins = int((nonzero < 0).sum())
    losses = int((nonzero > 0).sum())
    zero_sensitivity = {
        "n_pairs": int(len(deadline)),
        "wins": wins,
        "ties": int(len(deadline) - len(nonzero)),
        "losses": losses,
        "wilcoxon_zsplit_one_sided_p": float(
            wilcoxon(
                deadline, zero_method="zsplit", alternative="less"
            ).pvalue
        ),
        "wilcoxon_pratt_one_sided_p": float(
            wilcoxon(
                deadline, zero_method="pratt", alternative="less"
            ).pvalue
        ),
        "wilcoxon_drop_zeros_one_sided_p": float(
            wilcoxon(
                deadline, zero_method="wilcox", alternative="less"
            ).pvalue
        ),
        "exact_sign_test_one_sided_p": float(
            binomtest(
                wins,
                wins + losses,
                p=0.5,
                alternative="greater",
            ).pvalue
        ),
    }

    cell_tests = []
    for metric in ["p95_latency", "mean_network_delay"]:
        raw_p = []
        cell_rows = []
        for (scale, scenario), group in robustness.groupby(
            ["scale", "scenario"]
        ):
            values = paired(group, metric, ["seed"], True).to_numpy(float)
            pvalue = float(
                wilcoxon(
                    values, zero_method="pratt", alternative="less"
                ).pvalue
            )
            raw_p.append(pvalue)
            cell_rows.append(
                {
                    "metric": metric,
                    "scale": scale,
                    "scenario": scenario,
                    "raw_p": pvalue,
                }
            )
        adjusted = holm(raw_p)
        for row, value in zip(cell_rows, adjusted):
            row["holm_p"] = float(value)
            cell_tests.append(row)

    stratified = {
        metric: blocked_sign_flip(
            robustness,
            metric,
            relative,
            ["scale", "scenario"],
        )
        for metric, relative in METRICS.items()
    }

    report = {
        "directional_counts": records,
        "deadline_zero_method_sensitivity": zero_sensitivity,
        "cell_level_holm_tests": cell_tests,
        "blocked_sign_flip_sensitivity": stratified,
        "primary_inference_note": (
            "The pre-registered pooled analysis remains primary. Cell-level, "
            "blocked, and directional analyses are sensitivity evidence."
        ),
    }
    (AUDITS / "DIRECTIONAL_SENSITIVITY.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    pooled = counts[
        (counts.campaign == "Robustness") & (counts.cell == "pooled")
    ]
    lines = [
        "# Directional and Statistical Sensitivity Audit",
        "",
        "The pre-registered pooled analysis remains primary.",
        "",
        "## Robustness pooled direction counts",
        "",
        "| Metric | Wins | Ties | Losses | Worst regression |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in pooled.iterrows():
        lines.append(
            f"| {row.metric} | {row.wins} | {row.ties} | {row.losses} | "
            f"{row.worst_regression_display:.3f} "
            f"{row.worst_regression_display_unit} |"
        )
    lines += [
        "",
        "## Deadline zero-handling sensitivity",
        "",
        f"- zsplit: {zero_sensitivity['wilcoxon_zsplit_one_sided_p']:.6g}",
        f"- Pratt: {zero_sensitivity['wilcoxon_pratt_one_sided_p']:.6g}",
        f"- drop zeros: {zero_sensitivity['wilcoxon_drop_zeros_one_sided_p']:.6g}",
        f"- exact sign test: {zero_sensitivity['exact_sign_test_one_sided_p']:.6g}",
        "",
        "## Blocked sign-flip sensitivity",
        "",
    ]
    for metric, values in stratified.items():
        note = (
            "  (no permutation reached the observed statistic; cite as an "
            "upper bound)"
            if values["resolution_limited"]
            else ""
        )
        lines.append(
            f"- {metric}: effect={values['statistic_equal_weight_cell_mean']:.6g}, "
            f"p={values['p_display']} "
            f"({values['exceedances']}/{values['permutations']} permutations "
            f"at or beyond observed){note}"
        )
    (AUDITS / "DIRECTIONAL_SENSITIVITY_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    print(json.dumps({
        "deadline_zero_method_sensitivity": zero_sensitivity,
        "blocked_sign_flip_sensitivity": stratified,
    }, indent=2))


if __name__ == "__main__":
    main()

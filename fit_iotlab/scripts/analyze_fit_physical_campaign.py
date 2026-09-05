from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


RAW = Path(
    "results/FIT_PHYSICAL_CAMPAIGN/"
    "harmonic_campaign_results"
)

OUT = Path(
    "results/FIT_PHYSICAL_CAMPAIGN_FINAL_STATS"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

SEED = 20260827
N_BOOT = 20000

rng = np.random.default_rng(SEED)





summary = pd.read_csv(
    RAW / "campaign_summary.csv"
)

summary["regime"] = (
    summary["regime"]
    .astype(str)
)

summary["rep"] = (
    summary["rep"]
    .astype(int)
)


expected = {
    "nominal": 10,
    "tight": 10,
    "very_tight": 10,
}

print("=== INPUT AUDIT ===")

for regime, n_expected in expected.items():
    d = summary[
        summary["regime"] == regime
    ]

    reps = sorted(
        d["rep"]
        .astype(int)
        .tolist()
    )

    print(
        regime,
        "runs=",
        len(d),
        "reps=",
        reps,
    )

    if len(d) != n_expected:
        raise RuntimeError(
            f"{regime}: expected "
            f"{n_expected} runs"
        )

    if reps != list(range(1, 11)):
        raise RuntimeError(
            f"{regime}: unexpected reps"
        )

print()








def boot_mean_ci(values):
    x = np.asarray(
        values,
        dtype=float,
    )

    n = len(x)

    idx = rng.integers(
        0,
        n,
        size=(N_BOOT, n),
    )

    b = x[idx].mean(axis=1)

    return (
        float(np.quantile(b, 0.025)),
        float(np.quantile(b, 0.975)),
    )


def q1(x):
    return float(
        np.quantile(
            np.asarray(x, float),
            0.25,
        )
    )


def q3(x):
    return float(
        np.quantile(
            np.asarray(x, float),
            0.75,
        )
    )


def summarize_runs(
    d,
    label,
    analysis_type,
):
    d = (
        d.sort_values("rep")
        .copy()
    )

    response_lo, response_hi = (
        boot_mean_ci(
            d["mean_response_s"]
        )
    )

    p95_lo, p95_hi = (
        boot_mean_ci(
            d["p95_response_s"]
        )
    )

    compute_lo, compute_hi = (
        boot_mean_ci(
            d["mean_compute_s"]
        )
    )

    queue_lo, queue_hi = (
        boot_mean_ci(
            d["mean_queue_s"]
        )
    )

    miss_lo, miss_hi = (
        boot_mean_ci(
            d["miss_rate"]
        )
    )

    total_tasks = int(
        d["tasks"].sum()
    )

    total_misses = int(
        d["misses"].sum()
    )

    return {
        "analysis_type":
            analysis_type,

        "regime":
            label,

        "n_repetitions":
            int(len(d)),

        "n_tasks":
            total_tasks,

        "total_misses":
            total_misses,

        "pooled_task_miss_rate":
            (
                total_misses
                / total_tasks
            ),

        "repetitions_with_miss":
            int(
                (d["misses"] > 0)
                .sum()
            ),

        "mean_run_miss_rate":
            float(
                d["miss_rate"]
                .mean()
            ),

        "mean_run_miss_rate_ci95_lo":
            miss_lo,

        "mean_run_miss_rate_ci95_hi":
            miss_hi,

        "mean_response_s":
            float(
                d["mean_response_s"]
                .mean()
            ),

        "mean_response_ci95_lo":
            response_lo,

        "mean_response_ci95_hi":
            response_hi,

        "median_run_mean_response_s":
            float(
                d["mean_response_s"]
                .median()
            ),

        "q1_run_mean_response_s":
            q1(
                d["mean_response_s"]
            ),

        "q3_run_mean_response_s":
            q3(
                d["mean_response_s"]
            ),

        "mean_run_p95_response_s":
            float(
                d["p95_response_s"]
                .mean()
            ),

        "mean_run_p95_ci95_lo":
            p95_lo,

        "mean_run_p95_ci95_hi":
            p95_hi,

        "median_run_p95_response_s":
            float(
                d["p95_response_s"]
                .median()
            ),

        "mean_compute_s":
            float(
                d["mean_compute_s"]
                .mean()
            ),

        "mean_compute_ci95_lo":
            compute_lo,

        "mean_compute_ci95_hi":
            compute_hi,

        "median_run_mean_compute_s":
            float(
                d["mean_compute_s"]
                .median()
            ),

        "mean_queue_s":
            float(
                d["mean_queue_s"]
                .mean()
            ),

        "mean_queue_ci95_lo":
            queue_lo,

        "mean_queue_ci95_hi":
            queue_hi,

        "median_run_mean_queue_s":
            float(
                d["mean_queue_s"]
                .median()
            ),

        "max_observed_queue_s":
            float(
                d["max_queue_s"]
                .max()
            ),

        "mean_outside_worker_s":
            float(
                d[
                    "mean_outside_worker_s"
                ]
                .mean()
            ),

        "median_outside_worker_s":
            float(
                d[
                    "mean_outside_worker_s"
                ]
                .median()
            ),

        "max_dispatch_lag_s":
            float(
                d[
                    "max_dispatch_lag_s"
                ]
                .max()
            ),

        "mean_origin0_response_s":
            float(
                d[
                    "origin0_mean_response_s"
                ]
                .mean()
            ),

        "mean_origin1_response_s":
            float(
                d[
                    "origin1_mean_response_s"
                ]
                .mean()
            ),
    }





rows = []

for regime in [
    "nominal",
    "tight",
    "very_tight",
]:
    d = summary[
        summary["regime"] == regime
    ]

    rows.append(
        summarize_runs(
            d,
            regime,
            "PRIMARY_ALL_REPETITIONS",
        )
    )








vt_sensitivity = summary[
    (
        summary["regime"]
        == "very_tight"
    )
    & (
        ~summary["rep"]
        .isin([8, 9])
    )
]

rows.append(
    summarize_runs(
        vt_sensitivity,
        "very_tight_excluding_rep08_rep09",
        "SECONDARY_SENSITIVITY_ONLY",
    )
)


stats = pd.DataFrame(rows)

stats_path = (
    OUT
    / "physical_campaign_final_statistics.csv"
)

stats.to_csv(
    stats_path,
    index=False,
)





table = stats[
    [
        "analysis_type",
        "regime",
        "n_repetitions",
        "n_tasks",
        "total_misses",
        "pooled_task_miss_rate",
        "mean_response_s",
        "mean_response_ci95_lo",
        "mean_response_ci95_hi",
        "median_run_mean_response_s",
        "mean_run_p95_response_s",
        "mean_compute_s",
        "mean_queue_s",
        "max_observed_queue_s",
        "max_dispatch_lag_s",
    ]
].copy()

table_path = (
    OUT
    / "physical_campaign_manuscript_table.csv"
)

table.to_csv(
    table_path,
    index=False,
)





lines = []

lines.append(
    "# FIT Physical HARMONIC-EDGE Campaign — Final Statistics"
)

lines.append("")

lines.append(
    "Statistical unit: physical repetition."
)

lines.append(
    f"Bootstrap: repetition-level percentile bootstrap, "
    f"{N_BOOT} resamples, seed {SEED}."
)

lines.append("")

lines.append(
    "Primary results retain all completed repetitions, "
    "including very-tight reps 08 and 09."
)

lines.append(
    "The exclusion analysis is secondary sensitivity analysis only."
)

lines.append("")

for _, r in stats.iterrows():

    lines.append(
        f"## {r['regime']}"
    )

    lines.append("")

    lines.append(
        f"- Analysis: {r['analysis_type']}"
    )

    lines.append(
        f"- Repetitions: {int(r['n_repetitions'])}"
    )

    lines.append(
        f"- Tasks: {int(r['n_tasks'])}"
    )

    lines.append(
        f"- Deadline misses: "
        f"{int(r['total_misses'])}/"
        f"{int(r['n_tasks'])} "
        f"({100*r['pooled_task_miss_rate']:.2f}%)"
    )

    lines.append(
        f"- Repetitions with >=1 miss: "
        f"{int(r['repetitions_with_miss'])}/"
        f"{int(r['n_repetitions'])}"
    )

    lines.append(
        f"- Mean response: "
        f"{r['mean_response_s']:.6f} s "
        f"[95% bootstrap CI "
        f"{r['mean_response_ci95_lo']:.6f}, "
        f"{r['mean_response_ci95_hi']:.6f}]"
    )

    lines.append(
        f"- Median run mean response: "
        f"{r['median_run_mean_response_s']:.6f} s"
    )

    lines.append(
        f"- IQR run mean response: "
        f"[{r['q1_run_mean_response_s']:.6f}, "
        f"{r['q3_run_mean_response_s']:.6f}] s"
    )

    lines.append(
        f"- Mean run p95 response: "
        f"{r['mean_run_p95_response_s']:.6f} s"
    )

    lines.append(
        f"- Mean compute: "
        f"{r['mean_compute_s']:.6f} s"
    )

    lines.append(
        f"- Mean queue: "
        f"{r['mean_queue_s']:.6f} s"
    )

    lines.append(
        f"- Maximum observed queue: "
        f"{r['max_observed_queue_s']:.6f} s"
    )

    lines.append(
        f"- Maximum dispatch lag: "
        f"{1000*r['max_dispatch_lag_s']:.3f} ms"
    )

    lines.append("")


report_path = (
    OUT
    / "PHYSICAL_CAMPAIGN_FINAL_REPORT.md"
)

report_path.write_text(
    "\n".join(lines)
    + "\n"
)





freeze_path = (
    OUT
    / "FINAL_STATS_FROZEN.txt"
)

freeze_path.write_text(
    "status=FROZEN_FINAL_PHYSICAL_HARMONIC_STATISTICS\n"
    "experimental_unit=physical_repetition\n"
    f"bootstrap_resamples={N_BOOT}\n"
    f"bootstrap_seed={SEED}\n"
    "primary_analysis=all_10_repetitions_per_regime\n"
    "very_tight_rep08_rep09=retained_in_primary\n"
    "secondary_sensitivity=exclude_rep08_rep09_only\n"
    "transport=A8_Ethernet\n"
    "wireless_application_payload=false\n"
)





records = {}

for p in sorted(
    OUT.iterdir()
):
    if (
        p.is_file()
        and p.name
        != "final_stats_manifest.json"
    ):
        raw = p.read_bytes()

        records[p.name] = {
            "sha256":
                hashlib.sha256(
                    raw
                ).hexdigest(),

            "bytes":
                len(raw),
        }

manifest_path = (
    OUT
    / "final_stats_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        records,
        indent=2,
    )
)





pd.set_option(
    "display.max_columns",
    None,
)

print()
print(
    "=== PRIMARY + SENSITIVITY PHYSICAL STATISTICS ==="
)

display_cols = [
    "analysis_type",
    "regime",
    "n_repetitions",
    "n_tasks",
    "total_misses",
    "pooled_task_miss_rate",
    "mean_response_s",
    "mean_response_ci95_lo",
    "mean_response_ci95_hi",
    "median_run_mean_response_s",
    "mean_run_p95_response_s",
    "mean_compute_s",
    "mean_queue_s",
    "max_observed_queue_s",
    "max_dispatch_lag_s",
]

print(
    stats[
        display_cols
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.6f}",
    )
)

print()
print(
    "report:",
    report_path,
)

print(
    "manifest:",
    manifest_path,
)

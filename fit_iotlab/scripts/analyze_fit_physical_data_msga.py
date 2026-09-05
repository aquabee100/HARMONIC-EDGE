from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


RAW = Path(
    "results/FIT_PHYSICAL_DATA_MSGA_CAMPAIGN/"
    "data_msga_campaign_results"
)

OUT = Path(
    "results/FIT_PHYSICAL_DATA_MSGA_FINAL_STATS"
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

summary["regime"] = summary["regime"].astype(str)
summary["rep"] = summary["rep"].astype(int)


print("=== INPUT AUDIT ===")

for regime in [
    "nominal",
    "tight",
    "very_tight",
]:
    d = summary[
        summary["regime"] == regime
    ]

    reps = sorted(
        d["rep"].tolist()
    )

    print(
        regime,
        "runs=",
        len(d),
        "reps=",
        reps,
    )

    if len(d) != 10:
        raise RuntimeError(
            f"{regime}: expected 10 runs"
        )

    if reps != list(range(1, 11)):
        raise RuntimeError(
            f"{regime}: reps mismatch"
        )


def bootstrap_mean_ci(values):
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

    boot = x[idx].mean(axis=1)

    return (
        float(
            np.quantile(
                boot,
                0.025,
            )
        ),
        float(
            np.quantile(
                boot,
                0.975,
            )
        ),
    )


def summarize(regime):
    d = (
        summary[
            summary["regime"]
            == regime
        ]
        .sort_values("rep")
        .copy()
    )

    response_ci = bootstrap_mean_ci(
        d["mean_response_s"]
    )

    p95_ci = bootstrap_mean_ci(
        d["p95_response_s"]
    )

    compute_ci = bootstrap_mean_ci(
        d["mean_compute_s"]
    )

    queue_ci = bootstrap_mean_ci(
        d["mean_queue_s"]
    )

    miss_ci = bootstrap_mean_ci(
        d["miss_rate"]
    )

    tasks = int(
        d["tasks"].sum()
    )

    misses = int(
        d["misses"].sum()
    )

    return {
        "method":
            "DATA-MSGA",

        "scope":
            "registered_feasible",

        "regime":
            regime,

        "n_repetitions":
            len(d),

        "n_tasks":
            tasks,

        "total_misses":
            misses,

        "pooled_task_miss_rate":
            misses / tasks,

        "repetitions_with_miss":
            int(
                (d["misses"] > 0)
                .sum()
            ),

        "mean_run_miss_rate":
            float(
                d["miss_rate"].mean()
            ),

        "mean_run_miss_rate_ci95_lo":
            miss_ci[0],

        "mean_run_miss_rate_ci95_hi":
            miss_ci[1],

        "mean_response_s":
            float(
                d[
                    "mean_response_s"
                ].mean()
            ),

        "mean_response_ci95_lo":
            response_ci[0],

        "mean_response_ci95_hi":
            response_ci[1],

        "median_run_mean_response_s":
            float(
                d[
                    "mean_response_s"
                ].median()
            ),

        "q1_run_mean_response_s":
            float(
                d[
                    "mean_response_s"
                ].quantile(0.25)
            ),

        "q3_run_mean_response_s":
            float(
                d[
                    "mean_response_s"
                ].quantile(0.75)
            ),

        "mean_run_p95_response_s":
            float(
                d[
                    "p95_response_s"
                ].mean()
            ),

        "mean_run_p95_ci95_lo":
            p95_ci[0],

        "mean_run_p95_ci95_hi":
            p95_ci[1],

        "mean_compute_s":
            float(
                d[
                    "mean_compute_s"
                ].mean()
            ),

        "mean_compute_ci95_lo":
            compute_ci[0],

        "mean_compute_ci95_hi":
            compute_ci[1],

        "mean_queue_s":
            float(
                d[
                    "mean_queue_s"
                ].mean()
            ),

        "mean_queue_ci95_lo":
            queue_ci[0],

        "mean_queue_ci95_hi":
            queue_ci[1],

        "max_observed_queue_s":
            float(
                d[
                    "max_queue_s"
                ].max()
            ),

        "mean_outside_worker_s":
            float(
                d[
                    "mean_outside_worker_s"
                ].mean()
            ),

        "max_dispatch_lag_s":
            float(
                d[
                    "max_dispatch_lag_s"
                ].max()
            ),
    }


rows = [
    summarize("nominal"),
    summarize("tight"),
    summarize("very_tight"),
]

stats = pd.DataFrame(rows)

stats_path = (
    OUT
    / "data_msga_physical_final_statistics.csv"
)

stats.to_csv(
    stats_path,
    index=False,
)






harmonic_path = Path(
    "results/FIT_PHYSICAL_CAMPAIGN_FINAL_STATS/"
    "physical_campaign_final_statistics.csv"
)

harmonic = pd.read_csv(
    harmonic_path
)

harmonic = harmonic[
    harmonic["analysis_type"]
    == "PRIMARY_ALL_REPETITIONS"
].copy()

harmonic["method"] = "HARMONIC-EDGE"

compare_rows = []

for regime in [
    "nominal",
    "tight",
    "very_tight",
]:

    h = harmonic[
        harmonic["regime"]
        == regime
    ].iloc[0]

    b = stats[
        stats["regime"]
        == regime
    ].iloc[0]

    h_resp = float(
        h["mean_response_s"]
    )

    b_resp = float(
        b["mean_response_s"]
    )

    compare_rows.append({
        "regime":
            regime,

        "harmonic_mean_response_s":
            h_resp,

        "data_msga_mean_response_s":
            b_resp,

        "harmonic_minus_data_msga_s":
            h_resp - b_resp,

        "harmonic_percent_change_vs_data_msga":
            100.0
            * (
                h_resp - b_resp
            )
            / b_resp,

        "harmonic_misses":
            int(
                h["total_misses"]
            ),

        "data_msga_misses":
            int(
                b["total_misses"]
            ),

        "comparison_scope":
            "DESCRIPTIVE_CROSS_RESERVATION_ONLY",
    })


comparison = pd.DataFrame(
    compare_rows
)

comparison_path = (
    OUT
    / "harmonic_vs_data_msga_cross_reservation_descriptive.csv"
)

comparison.to_csv(
    comparison_path,
    index=False,
)


report_lines = [
    "# DATA-MSGA Physical Campaign Final Statistics",
    "",
    (
        "Experimental unit: physical repetition. "
        "Confidence intervals use repetition-level "
        f"percentile bootstrap ({N_BOOT} resamples, "
        f"seed {SEED})."
    ),
    "",
    (
        "HARMONIC-EDGE versus DATA-MSGA values in the "
        "comparison table are descriptive only because "
        "the two methods were executed in different "
        "FIT IoT-LAB reservations."
    ),
    "",
]

for _, r in stats.iterrows():

    report_lines.extend([
        f"## {r['regime']}",
        "",
        (
            f"- Repetitions: "
            f"{int(r['n_repetitions'])}"
        ),
        (
            f"- Tasks: "
            f"{int(r['n_tasks'])}"
        ),
        (
            f"- Deadline misses: "
            f"{int(r['total_misses'])}/"
            f"{int(r['n_tasks'])} "
            f"({100*r['pooled_task_miss_rate']:.2f}%)"
        ),
        (
            f"- Mean response: "
            f"{r['mean_response_s']:.6f} s "
            f"[95% CI "
            f"{r['mean_response_ci95_lo']:.6f}, "
            f"{r['mean_response_ci95_hi']:.6f}]"
        ),
        (
            f"- Median run mean response: "
            f"{r['median_run_mean_response_s']:.6f} s"
        ),
        (
            f"- Mean run p95 response: "
            f"{r['mean_run_p95_response_s']:.6f} s"
        ),
        (
            f"- Mean compute: "
            f"{r['mean_compute_s']:.6f} s"
        ),
        (
            f"- Mean queue: "
            f"{r['mean_queue_s']:.6f} s"
        ),
        (
            f"- Maximum dispatch lag: "
            f"{1000*r['max_dispatch_lag_s']:.3f} ms"
        ),
        "",
    ])


report = (
    OUT
    / "DATA_MSGA_PHYSICAL_FINAL_REPORT.md"
)

report.write_text(
    "\n".join(report_lines)
    + "\n"
)


freeze = (
    OUT
    / "DATA_MSGA_FINAL_STATS_FROZEN.txt"
)

freeze.write_text(
    "status=FROZEN_FINAL_DATA_MSGA_PHYSICAL_STATISTICS\n"
    "experimental_unit=physical_repetition\n"
    f"bootstrap_resamples={N_BOOT}\n"
    f"bootstrap_seed={SEED}\n"
    "repetitions_per_regime=10\n"
    "comparison_to_harmonic=cross_reservation_descriptive_only\n"
    "paired_physical_inference=false\n"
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
        != "data_msga_final_stats_manifest.json"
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


manifest = (
    OUT
    / "data_msga_final_stats_manifest.json"
)

manifest.write_text(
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
    "=== DATA-MSGA FINAL PHYSICAL STATISTICS ==="
)

cols = [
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
        cols
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.6f}",
    )
)

print()
print(
    "=== HARMONIC VS DATA-MSGA ==="
)
print(
    "DESCRIPTIVE CROSS-RESERVATION ONLY"
)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.6f}",
    )
)

print()
print(
    "stats:",
    stats_path,
)
print(
    "comparison:",
    comparison_path,
)
print(
    "manifest:",
    manifest,
)

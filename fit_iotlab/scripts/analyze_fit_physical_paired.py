from pathlib import Path
import itertools
import hashlib
import json

import numpy as np
import pandas as pd


RAW = Path(
    "results/FIT_PHYSICAL_PAIRED_CAMPAIGN/"
    "paired_campaign_results"
)

OUT = Path(
    "results/FIT_PHYSICAL_PAIRED_FINAL_STATS"
)

OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260827
N_BOOT = 20000
TIE_EPS_S = 0.001

rng = np.random.default_rng(SEED)

pairs = pd.read_csv(RAW / "pair_summary.csv")
methods = pd.read_csv(RAW / "method_summary.csv")

REGIMES = [
    "nominal",
    "tight",
    "very_tight",
]






assert len(pairs) == 30
assert len(methods) == 60
assert int(methods["tasks"].sum()) == 1800
assert int(methods["misses"].sum()) == 0

for regime in REGIMES:
    d = pairs[pairs["regime"] == regime]

    assert len(d) == 10
    assert sorted(d["rep"].astype(int)) == list(range(1, 11))






def bootstrap_mean_ci(values):
    x = np.asarray(values, dtype=float)

    idx = rng.integers(
        0,
        len(x),
        size=(N_BOOT, len(x)),
    )

    boot = x[idx].mean(axis=1)

    return (
        float(np.quantile(boot, 0.025)),
        float(np.quantile(boot, 0.975)),
    )


def exact_signflip_pvalue(values):
    """
    Exact two-sided paired sign-flip test on the mean.
    With n=10 pairs there are only 2^10 = 1024 assignments.
    """
    x = np.asarray(values, dtype=float)

    observed = abs(float(x.mean()))

    permuted = []

    for signs in itertools.product(
        [-1.0, 1.0],
        repeat=len(x),
    ):
        signs = np.asarray(signs)

        permuted.append(
            abs(float(np.mean(x * signs)))
        )

    permuted = np.asarray(permuted)

    return float(
        np.mean(
            permuted >= observed - 1e-15
        )
    )






primary_rows = []

for regime in REGIMES:

    d = (
        pairs[
            pairs["regime"] == regime
        ]
        .sort_values("rep")
        .copy()
    )

    diff = (
        d["harmonic_mean_response_s"]
        - d["data_msga_mean_response_s"]
    ).to_numpy(float)

    pair_pct = (
        100.0
        * diff
        / d["data_msga_mean_response_s"].to_numpy(float)
    )

    p95_diff = (
        d["harmonic_p95_response_s"]
        - d["data_msga_p95_response_s"]
    ).to_numpy(float)

    compute_diff = (
        d["harmonic_mean_compute_s"]
        - d["data_msga_mean_compute_s"]
    ).to_numpy(float)

    queue_diff = (
        d["harmonic_mean_queue_s"]
        - d["data_msga_mean_queue_s"]
    ).to_numpy(float)

    h_mean = float(
        d["harmonic_mean_response_s"].mean()
    )

    data_mean = float(
        d["data_msga_mean_response_s"].mean()
    )

    diff_ci = bootstrap_mean_ci(diff)
    pct_ci = bootstrap_mean_ci(pair_pct)
    p95_ci = bootstrap_mean_ci(p95_diff)
    compute_ci = bootstrap_mean_ci(compute_diff)
    queue_ci = bootstrap_mean_ci(queue_diff)

    strict_wins = int((diff < 0).sum())
    strict_losses = int((diff > 0).sum())
    strict_ties = int((diff == 0).sum())

    practical_wins = int(
        (diff < -TIE_EPS_S).sum()
    )

    practical_losses = int(
        (diff > TIE_EPS_S).sum()
    )

    practical_ties = int(
        (np.abs(diff) <= TIE_EPS_S).sum()
    )

    primary_rows.append({
        "regime":
            regime,

        "n_pairs":
            len(d),

        "harmonic_mean_response_s":
            h_mean,

        "data_msga_mean_response_s":
            data_mean,

        "mean_paired_difference_s_H_minus_D":
            float(diff.mean()),

        "paired_difference_ci95_lo":
            diff_ci[0],

        "paired_difference_ci95_hi":
            diff_ci[1],

        "percent_change_from_ratio_of_means":
            100.0
            * (h_mean - data_mean)
            / data_mean,

        "mean_pair_percent_change":
            float(pair_pct.mean()),

        "mean_pair_percent_ci95_lo":
            pct_ci[0],

        "mean_pair_percent_ci95_hi":
            pct_ci[1],

        "exact_signflip_p_two_sided":
            exact_signflip_pvalue(diff),

        "strict_H_wins":
            strict_wins,

        "strict_ties":
            strict_ties,

        "strict_H_losses":
            strict_losses,

        "practical_1ms_H_wins":
            practical_wins,

        "practical_1ms_ties":
            practical_ties,

        "practical_1ms_H_losses":
            practical_losses,

        "mean_p95_difference_s_H_minus_D":
            float(p95_diff.mean()),

        "p95_difference_ci95_lo":
            p95_ci[0],

        "p95_difference_ci95_hi":
            p95_ci[1],

        "mean_compute_difference_s_H_minus_D":
            float(compute_diff.mean()),

        "compute_difference_ci95_lo":
            compute_ci[0],

        "compute_difference_ci95_hi":
            compute_ci[1],

        "mean_queue_difference_s_H_minus_D":
            float(queue_diff.mean()),

        "queue_difference_ci95_lo":
            queue_ci[0],

        "queue_difference_ci95_hi":
            queue_ci[1],

        "harmonic_total_misses":
            int(d["harmonic_misses"].sum()),

        "data_msga_total_misses":
            int(d["data_msga_misses"].sum()),
    })


primary = pd.DataFrame(primary_rows)






order_rows = []

for regime in REGIMES:

    d = pairs[
        pairs["regime"] == regime
    ].copy()

    for order in [
        "HARMONIC->DATA_MSGA",
        "DATA_MSGA->HARMONIC",
    ]:

        x = d[
            d["pair_order"] == order
        ].copy()

        diff = (
            x["harmonic_mean_response_s"]
            - x["data_msga_mean_response_s"]
        ).to_numpy(float)

        order_rows.append({
            "regime":
                regime,

            "pair_order":
                order,

            "n_pairs":
                len(x),

            "mean_H_minus_D_s":
                float(diff.mean()),

            "median_H_minus_D_s":
                float(np.median(diff)),

            "H_wins":
                int((diff < 0).sum()),

            "H_losses":
                int((diff > 0).sum()),
        })


order_stats = pd.DataFrame(order_rows)






interaction_rows = []

for regime in REGIMES:

    d = pairs[
        pairs["regime"] == regime
    ]

    h_first = d[
        d["pair_order"]
        == "HARMONIC->DATA_MSGA"
    ]

    data_first = d[
        d["pair_order"]
        == "DATA_MSGA->HARMONIC"
    ]

    h_first_diff = (
        h_first["harmonic_mean_response_s"]
        - h_first["data_msga_mean_response_s"]
    ).to_numpy(float)

    data_first_diff = (
        data_first["harmonic_mean_response_s"]
        - data_first["data_msga_mean_response_s"]
    ).to_numpy(float)

    interaction_rows.append({
        "regime":
            regime,

        "H_first_n":
            len(h_first_diff),

        "DATA_first_n":
            len(data_first_diff),

        "H_first_mean_H_minus_D_s":
            float(h_first_diff.mean()),

        "DATA_first_mean_H_minus_D_s":
            float(data_first_diff.mean()),

        "order_interaction_s":
            float(
                h_first_diff.mean()
                - data_first_diff.mean()
            ),
    })


interaction = pd.DataFrame(
    interaction_rows
)






method_rows = []

for regime in REGIMES:

    for method in [
        "HARMONIC",
        "DATA_MSGA",
    ]:

        d = methods[
            (methods["regime"] == regime)
            & (methods["method"] == method)
        ]

        method_rows.append({
            "regime":
                regime,

            "method":
                method,

            "n_replays":
                len(d),

            "tasks":
                int(d["tasks"].sum()),

            "misses":
                int(d["misses"].sum()),

            "mean_response_s":
                float(
                    d["mean_response_s"].mean()
                ),

            "mean_p95_response_s":
                float(
                    d["p95_response_s"].mean()
                ),

            "mean_compute_s":
                float(
                    d["mean_compute_s"].mean()
                ),

            "mean_queue_s":
                float(
                    d["mean_queue_s"].mean()
                ),

            "mean_outside_worker_s":
                float(
                    d["mean_outside_worker_s"].mean()
                ),

            "max_queue_s":
                float(
                    d["max_queue_s"].max()
                ),

            "max_dispatch_lag_s":
                float(
                    d["max_dispatch_lag_s"].max()
                ),
        })


method_stats = pd.DataFrame(
    method_rows
)






primary.to_csv(
    OUT / "paired_primary_statistics.csv",
    index=False,
)

order_stats.to_csv(
    OUT / "paired_order_stratified.csv",
    index=False,
)

interaction.to_csv(
    OUT / "paired_order_interaction.csv",
    index=False,
)

method_stats.to_csv(
    OUT / "paired_method_descriptive.csv",
    index=False,
)






lines = [
    "# FIT Paired Physical HARMONIC-EDGE vs DATA-MSGA",
    "",
    "Design: same-reservation matched pairs.",
    "",
    "Experimental unit: physical pair/repetition.",
    "",
    (
        f"Paired percentile bootstrap: {N_BOOT} "
        f"resamples, seed {SEED}."
    ),
    "",
    (
        "Exact two-sided paired sign-flip test is applied "
        "to the mean HARMONIC minus DATA-MSGA response-time "
        "difference."
    ),
    "",
    (
        "Negative H-D values favor HARMONIC-EDGE; "
        "positive H-D values favor DATA-MSGA."
    ),
    "",
    (
        "The replay uses A8 Ethernet application communication; "
        "it does not validate application-level M3/IEEE 802.15.4 "
        "routing latency."
    ),
    "",
]


for _, r in primary.iterrows():

    lines.extend([
        f"## {r['regime']}",
        "",
        (
            f"- HARMONIC mean response: "
            f"{r['harmonic_mean_response_s']:.6f} s"
        ),
        (
            f"- DATA-MSGA mean response: "
            f"{r['data_msga_mean_response_s']:.6f} s"
        ),
        (
            f"- Mean paired H-D: "
            f"{r['mean_paired_difference_s_H_minus_D']:+.6f} s "
            f"[95% CI "
            f"{r['paired_difference_ci95_lo']:+.6f}, "
            f"{r['paired_difference_ci95_hi']:+.6f}]"
        ),
        (
            f"- Ratio-of-means change: "
            f"{r['percent_change_from_ratio_of_means']:+.3f}%"
        ),
        (
            f"- Exact sign-flip p: "
            f"{r['exact_signflip_p_two_sided']:.6f}"
        ),
        (
            f"- Strict H W/T/L: "
            f"{int(r['strict_H_wins'])}/"
            f"{int(r['strict_ties'])}/"
            f"{int(r['strict_H_losses'])}"
        ),
        (
            f"- 1-ms practical H W/T/L: "
            f"{int(r['practical_1ms_H_wins'])}/"
            f"{int(r['practical_1ms_ties'])}/"
            f"{int(r['practical_1ms_H_losses'])}"
        ),
        (
            f"- Mean p95 H-D: "
            f"{r['mean_p95_difference_s_H_minus_D']:+.6f} s"
        ),
        (
            f"- Mean compute H-D: "
            f"{r['mean_compute_difference_s_H_minus_D']:+.6f} s"
        ),
        (
            f"- Mean queue H-D: "
            f"{r['mean_queue_difference_s_H_minus_D']:+.6f} s"
        ),
        (
            f"- Misses H/D: "
            f"{int(r['harmonic_total_misses'])}/"
            f"{int(r['data_msga_total_misses'])}"
        ),
        "",
    ])


(
    OUT / "PAIRED_PHYSICAL_FINAL_REPORT.md"
).write_text(
    "\n".join(lines) + "\n"
)


(
    OUT / "PAIRED_FINAL_STATS_FROZEN.txt"
).write_text(
    "status=FROZEN_PAIRED_PHYSICAL_FINAL_STATISTICS\n"
    "experiment_id=448488\n"
    "experimental_unit=matched_physical_pair\n"
    f"bootstrap_resamples={N_BOOT}\n"
    f"bootstrap_seed={SEED}\n"
    "exact_test=paired_sign_flip_randomization\n"
    "pairs_per_regime=10\n"
    "total_pairs=30\n"
    "total_replays=60\n"
    "total_task_executions=1800\n"
    "method_order=counterbalanced_AB_BA\n"
    f"practical_tie_threshold_s={TIE_EPS_S}\n"
    "transport=A8_Ethernet\n"
    "wireless_application_payload=false\n"
)






manifest = (
    OUT /
    "paired_final_stats_manifest.json"
)

records = {}

for p in sorted(OUT.iterdir()):

    if p.is_file() and p != manifest:

        raw = p.read_bytes()

        records[p.name] = {
            "sha256":
                hashlib.sha256(raw).hexdigest(),

            "bytes":
                len(raw),
        }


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
print("=== PRIMARY PAIRED STATISTICS ===")

print(
    primary[
        [
            "regime",
            "n_pairs",
            "harmonic_mean_response_s",
            "data_msga_mean_response_s",
            "mean_paired_difference_s_H_minus_D",
            "paired_difference_ci95_lo",
            "paired_difference_ci95_hi",
            "percent_change_from_ratio_of_means",
            "exact_signflip_p_two_sided",
            "strict_H_wins",
            "strict_ties",
            "strict_H_losses",
            "practical_1ms_H_wins",
            "practical_1ms_ties",
            "practical_1ms_H_losses",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print()
print("=== DECOMPOSITION ===")

print(
    primary[
        [
            "regime",
            "mean_p95_difference_s_H_minus_D",
            "p95_difference_ci95_lo",
            "p95_difference_ci95_hi",
            "mean_compute_difference_s_H_minus_D",
            "compute_difference_ci95_lo",
            "compute_difference_ci95_hi",
            "mean_queue_difference_s_H_minus_D",
            "queue_difference_ci95_lo",
            "queue_difference_ci95_hi",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print()
print("=== ORDER STRATIFICATION ===")

print(
    order_stats.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print()
print("=== ORDER INTERACTION ===")

print(
    interaction.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print()
print("outputs:", OUT)
print("manifest:", manifest)

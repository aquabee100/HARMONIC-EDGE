from pathlib import Path
import re

import numpy as np
import pandas as pd


CAMPAIGN = Path(
    "results/FIT_PHYSICAL_PAIRED_CAMPAIGN"
)

RAW = (
    CAMPAIGN /
    "paired_campaign_results"
)

PREFLIGHT = (
    CAMPAIGN /
    "paired_compute_preflight.txt"
)

OUT = Path(
    "results/FIT_PHYSICAL_SERVER_EXPOSURE_ANALYSIS"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

SEED = 20260827
N_BOOT = 20000

rng = np.random.default_rng(SEED)

REGIMES = [
    "nominal",
    "tight",
    "very_tight",
]

METHODS = [
    "HARMONIC",
    "DATA_MSGA",
]

PHYSICAL_NODE = {
    2: "A8-3",
    3: "A8-4",
    4: "A8-7",
    5: "A8-8",
    6: "A8-11",
    7: "A8-14",
}


def bootstrap_mean_ci(values):
    x = np.asarray(
        values,
        dtype=float,
    )

    if len(x) == 0:
        return (
            np.nan,
            np.nan,
        )

    idx = rng.integers(
        0,
        len(x),
        size=(
            N_BOOT,
            len(x),
        ),
    )

    boot = (
        x[idx]
        .mean(axis=1)
    )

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






all_frames = []

placement_reference = {}

required = {
    "task_id",
    "origin_model",
    "server",
    "measured_response_s",
    "measured_queue_wait_s",
    "measured_compute_s",
    "measured_outside_worker_s",
    "compute_units",
    "payload_mb",
    "measured_met_deadline",
}

for method in METHODS:

    for regime in REGIMES:

        ref_mapping = None

        for rep in range(
            1,
            11,
        ):

            p = (
                RAW
                / method
                / regime
                / f"rep{rep:02d}"
                / "merged.csv"
            )

            assert p.exists(), p

            d = pd.read_csv(p)

            missing = (
                required
                - set(d.columns)
            )

            assert not missing, (
                p,
                missing,
            )

            assert len(d) == 30

            assert (
                d["task_id"]
                .astype(int)
                .nunique()
                == 30
            )

            mapping = dict(
                zip(
                    d["task_id"]
                    .astype(int),
                    d["server"]
                    .astype(int),
                )
            )

            if ref_mapping is None:
                ref_mapping = mapping
            else:
                assert (
                    mapping
                    == ref_mapping
                ), (
                    "placement changed",
                    method,
                    regime,
                    rep,
                )

            d = d.copy()

            d["method"] = method
            d["regime"] = regime
            d["rep"] = rep

            all_frames.append(d)

        placement_reference[
            (
                method,
                regime,
            )
        ] = ref_mapping


all_runs = pd.concat(
    all_frames,
    ignore_index=True,
)

all_runs[
    "compute_s_per_unit"
] = (
    all_runs[
        "measured_compute_s"
    ]
    /
    all_runs[
        "compute_units"
    ]
)


print(
    "=== RAW REPLAY AUDIT ==="
)

print(
    "rows:",
    len(all_runs),
)

print(
    "expected:",
    60 * 30,
)

print(
    "misses:",
    int(
        (
            ~all_runs[
                "measured_met_deadline"
            ].astype(bool)
        ).sum()
    ),
)

assert (
    len(all_runs)
    == 1800
)







fixed = (
    all_runs[
        all_runs["rep"] == 1
    ]
    .copy()
)

exposure = (
    fixed
    .groupby(
        [
            "regime",
            "method",
            "server",
        ],
        as_index=False,
    )
    .agg(
        n_tasks_per_replay=(
            "task_id",
            "size",
        ),
        compute_units_per_replay=(
            "compute_units",
            "sum",
        ),
        payload_mb_per_replay=(
            "payload_mb",
            "sum",
        ),
    )
)

exposure[
    "physical_node"
] = (
    exposure["server"]
    .map(PHYSICAL_NODE)
)

exposure[
    "task_fraction"
] = (
    exposure[
        "n_tasks_per_replay"
    ]
    / 30.0
)






preflight_rows = []

if PREFLIGHT.exists():

    text = PREFLIGHT.read_text()

    pattern = re.compile(
        r"model=(\d+)\s+"
        r"mean=([0-9.]+)s\s+"
        r"relative_to_median=([0-9.]+)x"
    )

    for model, mean_s, rel in pattern.findall(
        text
    ):
        model = int(model)

        preflight_rows.append({
            "server":
                model,

            "physical_node":
                PHYSICAL_NODE.get(
                    model,
                    "unknown",
                ),

            "preflight_mean_s_for_0p7_units":
                float(mean_s),

            "relative_to_median":
                float(rel),

            "preflight_s_per_unit":
                float(mean_s)
                / 0.7,
        })


preflight = pd.DataFrame(
    preflight_rows
)

assert len(preflight) == 6






observed_rates = (
    all_runs
    .groupby(
        [
            "regime",
            "method",
            "server",
        ],
        as_index=False,
    )
    .agg(
        n_observations=(
            "task_id",
            "size",
        ),
        n_unique_tasks=(
            "task_id",
            "nunique",
        ),
        mean_compute_s=(
            "measured_compute_s",
            "mean",
        ),
        median_compute_s=(
            "measured_compute_s",
            "median",
        ),
        mean_compute_s_per_unit=(
            "compute_s_per_unit",
            "mean",
        ),
        median_compute_s_per_unit=(
            "compute_s_per_unit",
            "median",
        ),
        std_compute_s_per_unit=(
            "compute_s_per_unit",
            "std",
        ),
    )
)

observed_rates[
    "physical_node"
] = (
    observed_rates[
        "server"
    ].map(PHYSICAL_NODE)
)



pooled_rates = (
    all_runs
    .groupby(
        [
            "regime",
            "server",
        ],
        as_index=False,
    )
    .agg(
        pooled_mean_compute_s_per_unit=(
            "compute_s_per_unit",
            "mean",
        ),
        pooled_median_compute_s_per_unit=(
            "compute_s_per_unit",
            "median",
        ),
        pooled_n=(
            "task_id",
            "size",
        ),
    )
)

pooled_rates[
    "physical_node"
] = (
    pooled_rates[
        "server"
    ].map(PHYSICAL_NODE)
)







pair_frames = []

for regime in REGIMES:

    for rep in range(
        1,
        11,
    ):

        h = (
            all_runs[
                (
                    all_runs[
                        "method"
                    ]
                    == "HARMONIC"
                )
                &
                (
                    all_runs[
                        "regime"
                    ]
                    == regime
                )
                &
                (
                    all_runs[
                        "rep"
                    ]
                    == rep
                )
            ]
            .copy()
        )

        d = (
            all_runs[
                (
                    all_runs[
                        "method"
                    ]
                    == "DATA_MSGA"
                )
                &
                (
                    all_runs[
                        "regime"
                    ]
                    == regime
                )
                &
                (
                    all_runs[
                        "rep"
                    ]
                    == rep
                )
            ]
            .copy()
        )

        x = h.merge(
            d,
            on="task_id",
            suffixes=(
                "_H",
                "_D",
            ),
            validate="one_to_one",
        )

        assert len(x) == 30

        assert np.allclose(
            x[
                "compute_units_H"
            ],
            x[
                "compute_units_D"
            ],
        )

        assert (
            x[
                "origin_model_H"
            ]
            .astype(int)
            .equals(
                x[
                    "origin_model_D"
                ]
                .astype(int)
            )
        )

        x["regime"] = regime
        x["rep"] = rep

        x["server_H"] = (
            x["server_H"]
            .astype(int)
        )

        x["server_D"] = (
            x["server_D"]
            .astype(int)
        )

        x["same_server"] = (
            x["server_H"]
            == x["server_D"]
        )

        x[
            "placement_relation"
        ] = np.where(
            x["same_server"],
            "same_server",
            "different_server",
        )

        def server2_category(row):

            h2 = (
                int(row["server_H"])
                == 2
            )

            d2 = (
                int(row["server_D"])
                == 2
            )

            if h2 and d2:
                return "both_server2"

            if h2 and not d2:
                return "H_server2_only"

            if d2 and not h2:
                return "D_server2_only"

            if (
                int(row["server_H"])
                == int(row["server_D"])
            ):
                return "same_non2"

            return "different_non2"

        x[
            "server2_category"
        ] = x.apply(
            server2_category,
            axis=1,
        )

        x[
            "response_diff_s_H_minus_D"
        ] = (
            x[
                "measured_response_s_H"
            ]
            -
            x[
                "measured_response_s_D"
            ]
        )

        x[
            "compute_diff_s_H_minus_D"
        ] = (
            x[
                "measured_compute_s_H"
            ]
            -
            x[
                "measured_compute_s_D"
            ]
        )

        x[
            "queue_diff_s_H_minus_D"
        ] = (
            x[
                "measured_queue_wait_s_H"
            ]
            -
            x[
                "measured_queue_wait_s_D"
            ]
        )

        pair_frames.append(
            x[
                [
                    "regime",
                    "rep",
                    "task_id",
                    "origin_model_H",
                    "server_H",
                    "server_D",
                    "compute_units_H",
                    "payload_mb_H",
                    "same_server",
                    "placement_relation",
                    "server2_category",
                    "response_diff_s_H_minus_D",
                    "compute_diff_s_H_minus_D",
                    "queue_diff_s_H_minus_D",
                ]
            ].rename(
                columns={
                    "origin_model_H":
                        "origin_model",

                    "compute_units_H":
                        "compute_units",

                    "payload_mb_H":
                        "payload_mb",
                }
            )
        )


task_pairs = pd.concat(
    pair_frames,
    ignore_index=True,
)

assert len(task_pairs) == 900







relation_rep = (
    task_pairs
    .groupby(
        [
            "regime",
            "rep",
            "placement_relation",
        ],
        as_index=False,
    )
    .agg(
        n_tasks=(
            "task_id",
            "size",
        ),
        mean_response_diff_s=(
            "response_diff_s_H_minus_D",
            "mean",
        ),
        mean_compute_diff_s=(
            "compute_diff_s_H_minus_D",
            "mean",
        ),
        mean_queue_diff_s=(
            "queue_diff_s_H_minus_D",
            "mean",
        ),
    )
)

relation_rows = []

for regime in REGIMES:

    for relation in [
        "same_server",
        "different_server",
    ]:

        d = relation_rep[
            (
                relation_rep[
                    "regime"
                ]
                == regime
            )
            &
            (
                relation_rep[
                    "placement_relation"
                ]
                == relation
            )
        ]

        if len(d) == 0:
            continue

        resp_ci = bootstrap_mean_ci(
            d["mean_response_diff_s"]
        )

        compute_ci = bootstrap_mean_ci(
            d["mean_compute_diff_s"]
        )

        relation_rows.append({
            "regime":
                regime,

            "placement_relation":
                relation,

            "n_repetitions":
                len(d),

            "mean_tasks_per_rep":
                float(
                    d[
                        "n_tasks"
                    ].mean()
                ),

            "mean_response_diff_s_H_minus_D":
                float(
                    d[
                        "mean_response_diff_s"
                    ].mean()
                ),

            "response_ci95_lo":
                resp_ci[0],

            "response_ci95_hi":
                resp_ci[1],

            "mean_compute_diff_s_H_minus_D":
                float(
                    d[
                        "mean_compute_diff_s"
                    ].mean()
                ),

            "compute_ci95_lo":
                compute_ci[0],

            "compute_ci95_hi":
                compute_ci[1],

            "mean_queue_diff_s_H_minus_D":
                float(
                    d[
                        "mean_queue_diff_s"
                    ].mean()
                ),
        })


relation_summary = pd.DataFrame(
    relation_rows
)






server2_rows = []

for regime in REGIMES:

    for method in METHODS:

        d = fixed[
            (
                fixed["regime"]
                == regime
            )
            &
            (
                fixed["method"]
                == method
            )
        ]

        s2 = d[
            d["server"] == 2
        ]

        server2_rows.append({
            "regime":
                regime,

            "method":
                method,

            "server2_tasks_per_replay":
                len(s2),

            "server2_task_fraction":
                len(s2) / 30.0,

            "server2_compute_units_per_replay":
                float(
                    s2[
                        "compute_units"
                    ].sum()
                ),

            "total_compute_units_per_replay":
                float(
                    d[
                        "compute_units"
                    ].sum()
                ),
        })


server2_exposure = pd.DataFrame(
    server2_rows
)






cat_rep = (
    task_pairs
    .groupby(
        [
            "regime",
            "rep",
            "server2_category",
        ],
        as_index=False,
    )
    .agg(
        n_tasks=(
            "task_id",
            "size",
        ),
        mean_response_diff_s=(
            "response_diff_s_H_minus_D",
            "mean",
        ),
        mean_compute_diff_s=(
            "compute_diff_s_H_minus_D",
            "mean",
        ),
    )
)

cat_rows = []

for (
    regime,
    category
) in (
    cat_rep[
        [
            "regime",
            "server2_category",
        ]
    ]
    .drop_duplicates()
    .itertuples(
        index=False,
        name=None,
    )
):

    d = cat_rep[
        (
            cat_rep[
                "regime"
            ]
            == regime
        )
        &
        (
            cat_rep[
                "server2_category"
            ]
            == category
        )
    ]

    resp_ci = bootstrap_mean_ci(
        d[
            "mean_response_diff_s"
        ]
    )

    compute_ci = bootstrap_mean_ci(
        d[
            "mean_compute_diff_s"
        ]
    )

    cat_rows.append({
        "regime":
            regime,

        "server2_category":
            category,

        "n_repetitions":
            len(d),

        "mean_tasks_per_rep":
            float(
                d[
                    "n_tasks"
                ].mean()
            ),

        "mean_response_diff_s_H_minus_D":
            float(
                d[
                    "mean_response_diff_s"
                ].mean()
            ),

        "response_ci95_lo":
            resp_ci[0],

        "response_ci95_hi":
            resp_ci[1],

        "mean_compute_diff_s_H_minus_D":
            float(
                d[
                    "mean_compute_diff_s"
                ].mean()
            ),

        "compute_ci95_lo":
            compute_ci[0],

        "compute_ci95_hi":
            compute_ci[1],
    })


server2_category_summary = pd.DataFrame(
    cat_rows
)










standardized_method_rows = []

for regime in REGIMES:

    rates = pooled_rates[
        pooled_rates[
            "regime"
        ]
        == regime
    ][
        [
            "server",
            "pooled_mean_compute_s_per_unit",
        ]
    ]

    for method in METHODS:

        d = fixed[
            (
                fixed["regime"]
                == regime
            )
            &
            (
                fixed["method"]
                == method
            )
        ][
            [
                "task_id",
                "server",
                "compute_units",
            ]
        ].copy()

        d = d.merge(
            rates,
            on="server",
            how="left",
            validate="many_to_one",
        )

        assert (
            d[
                "pooled_mean_compute_s_per_unit"
            ]
            .notna()
            .all()
        )

        d[
            "standardized_expected_compute_s"
        ] = (
            d[
                "compute_units"
            ]
            *
            d[
                "pooled_mean_compute_s_per_unit"
            ]
        )

        observed = all_runs[
            (
                all_runs[
                    "regime"
                ]
                == regime
            )
            &
            (
                all_runs[
                    "method"
                ]
                == method
            )
        ][
            "measured_compute_s"
        ].mean()

        standardized_method_rows.append({
            "regime":
                regime,

            "method":
                method,

            "standardized_expected_compute_s":
                float(
                    d[
                        "standardized_expected_compute_s"
                    ].mean()
                ),

            "observed_mean_compute_s":
                float(observed),
        })


standardized_methods = pd.DataFrame(
    standardized_method_rows
)

standardized_rows = []

for regime in REGIMES:

    h = standardized_methods[
        (
            standardized_methods[
                "regime"
            ]
            == regime
        )
        &
        (
            standardized_methods[
                "method"
            ]
            == "HARMONIC"
        )
    ].iloc[0]

    d = standardized_methods[
        (
            standardized_methods[
                "regime"
            ]
            == regime
        )
        &
        (
            standardized_methods[
                "method"
            ]
            == "DATA_MSGA"
        )
    ].iloc[0]

    standardized_rows.append({
        "regime":
            regime,

        "H_standardized_compute_s":
            h[
                "standardized_expected_compute_s"
            ],

        "D_standardized_compute_s":
            d[
                "standardized_expected_compute_s"
            ],

        "standardized_server_mix_H_minus_D_s":
            (
                h[
                    "standardized_expected_compute_s"
                ]
                -
                d[
                    "standardized_expected_compute_s"
                ]
            ),

        "H_observed_compute_s":
            h[
                "observed_mean_compute_s"
            ],

        "D_observed_compute_s":
            d[
                "observed_mean_compute_s"
            ],

        "observed_compute_H_minus_D_s":
            (
                h[
                    "observed_mean_compute_s"
                ]
                -
                d[
                    "observed_mean_compute_s"
                ]
            ),
    })


standardized = pd.DataFrame(
    standardized_rows
)






exposure.to_csv(
    OUT /
    "server_exposure_counts.csv",
    index=False,
)

preflight.to_csv(
    OUT /
    "preflight_server_rates.csv",
    index=False,
)

observed_rates.to_csv(
    OUT /
    "observed_server_compute_rates.csv",
    index=False,
)

pooled_rates.to_csv(
    OUT /
    "pooled_server_compute_rates.csv",
    index=False,
)

task_pairs.to_csv(
    OUT /
    "task_matched_pair_decomposition.csv",
    index=False,
)

relation_summary.to_csv(
    OUT /
    "same_vs_different_server_summary.csv",
    index=False,
)

server2_exposure.to_csv(
    OUT /
    "server2_exposure_summary.csv",
    index=False,
)

server2_category_summary.to_csv(
    OUT /
    "server2_category_summary.csv",
    index=False,
)

standardized.to_csv(
    OUT /
    "standardized_server_mix_effect.csv",
    index=False,
)






print()
print(
    "=== PREFLIGHT SERVER STATE ==="
)

print(
    preflight.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.6f}",
    )
)


print()
print(
    "=== TASK EXPOSURE PER REPLAY ==="
)

pivot = exposure.pivot_table(
    index=[
        "regime",
        "method",
    ],
    columns="server",
    values="n_tasks_per_replay",
    fill_value=0,
)

print(
    pivot.to_string()
)


print()
print(
    "=== MODEL-2 / A8-3 EXPOSURE ==="
)

print(
    server2_exposure.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.6f}",
    )
)


print()
print(
    "=== SAME VS DIFFERENT SERVER ==="
)

print(
    relation_summary.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.6f}",
    )
)


print()
print(
    "=== SERVER-2 CATEGORY EFFECTS ==="
)

print(
    server2_category_summary.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.6f}",
    )
)


print()
print(
    "=== STANDARDIZED SERVER-MIX EFFECT ==="
)

print(
    standardized.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.6f}",
    )
)


print()
print(
    "outputs:",
    OUT,
)

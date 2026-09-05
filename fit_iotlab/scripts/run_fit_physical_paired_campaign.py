from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import run_fit_physical_campaign as base


METHODS = {
    "HARMONIC": {
        "nominal": {
            "tasks": "tasks_nominal.csv",
            "predictions": "pred_nominal_harmonic.csv",
        },
        "tight": {
            "tasks": "tasks_tight.csv",
            "predictions": "pred_tight_harmonic.csv",
        },
        "very_tight": {
            "tasks": "tasks_very_tight.csv",
            "predictions": "pred_very_tight_harmonic.csv",
        },
    },

    "DATA_MSGA": {
        "nominal": {
            "tasks": "tasks_nominal.csv",
            "predictions": "pred_nominal_data_msga.csv",
        },
        "tight": {
            "tasks": "tasks_tight.csv",
            "predictions": "pred_tight_data_msga.csv",
        },
        "very_tight": {
            "tasks": "tasks_very_tight.csv",
            "predictions": "pred_very_tight_data_msga.csv",
        },
    },
}


REGIMES = [
    "nominal",
    "tight",
    "very_tight",
]


def regime_order(rep):
    shift = (rep - 1) % 3

    return (
        REGIMES[shift:]
        + REGIMES[:shift]
    )


def method_order(rep):

    if rep % 2 == 1:
        return [
            "HARMONIC",
            "DATA_MSGA",
        ]

    return [
        "DATA_MSGA",
        "HARMONIC",
    ]


def write_method_summary(
    path,
    rows,
):
    fields = [
        "method",
        "regime",
        "rep",
        "pair_order",
        "sequence_position",
        "tasks",
        "misses",
        "miss_rate",
        "mean_response_s",
        "p95_response_s",
        "mean_queue_s",
        "max_queue_s",
        "mean_compute_s",
        "mean_outside_worker_s",
        "p95_outside_worker_s",
        "max_dispatch_lag_s",
        "origin0_mean_response_s",
        "origin1_mean_response_s",
        "wall_time_s",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        w.writeheader()

        for row in rows:
            w.writerow(
                {
                    k: row[k]
                    for k in fields
                }
            )


def write_pair_summary(
    path,
    rows,
):
    fields = [
        "regime",
        "rep",
        "pair_order",
        "harmonic_mean_response_s",
        "data_msga_mean_response_s",
        "harmonic_minus_data_msga_s",
        "harmonic_percent_change_vs_data_msga",
        "harmonic_p95_response_s",
        "data_msga_p95_response_s",
        "harmonic_misses",
        "data_msga_misses",
        "harmonic_mean_queue_s",
        "data_msga_mean_queue_s",
        "harmonic_mean_compute_s",
        "data_msga_mean_compute_s",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        w.writeheader()

        for row in rows:
            w.writerow(
                {
                    k: row[k]
                    for k in fields
                }
            )


def build_pair_row(
    regime,
    rep,
    order,
    h,
    d,
):
    h_resp = float(
        h["mean_response_s"]
    )

    d_resp = float(
        d["mean_response_s"]
    )

    return {
        "regime":
            regime,

        "rep":
            rep,

        "pair_order":
            "->".join(order),

        "harmonic_mean_response_s":
            h_resp,

        "data_msga_mean_response_s":
            d_resp,

        "harmonic_minus_data_msga_s":
            h_resp - d_resp,

        "harmonic_percent_change_vs_data_msga":
            100.0
            * (h_resp - d_resp)
            / d_resp,

        "harmonic_p95_response_s":
            h["p95_response_s"],

        "data_msga_p95_response_s":
            d["p95_response_s"],

        "harmonic_misses":
            h["misses"],

        "data_msga_misses":
            d["misses"],

        "harmonic_mean_queue_s":
            h["mean_queue_s"],

        "data_msga_mean_queue_s":
            d["mean_queue_s"],

        "harmonic_mean_compute_s":
            h["mean_compute_s"],

        "data_msga_mean_compute_s":
            d["mean_compute_s"],
    }


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--experiment-id",
        required=True,
    )

    ap.add_argument(
        "--reps",
        type=int,
        default=10,
    )

    ap.add_argument(
        "--input-root",
        default=str(
            Path.home()
            / "paired_campaign_inputs"
        ),
    )

    ap.add_argument(
        "--replay",
        default=str(
            Path.home()
            / "gateway_replay_v2.py"
        ),
    )

    ap.add_argument(
        "--node-map",
        default=str(
            Path.home()
            / "node_map_fit_ip.json"
        ),
    )

    ap.add_argument(
        "--out-root",
        default=str(
            Path.home()
            / "paired_campaign_results"
        ),
    )

    args = ap.parse_args()

    input_root = Path(
        args.input_root
    ).expanduser()

    replay = Path(
        args.replay
    ).expanduser()

    node_map = Path(
        args.node_map
    ).expanduser()

    out_root = Path(
        args.out_root
    ).expanduser()

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = {
        "campaign_start_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "experiment_id":
            str(args.experiment_id),

        "site":
            "FIT_IoT_LAB_Grenoble",

        "methods": [
            "HARMONIC_EDGE_100ms",
            "DATA_MSGA_registered_feasible",
        ],

        "workload_revision":
            "V2",

        "repetitions_per_regime":
            args.reps,

        "pairing":
            "same_reservation_back_to_back",

        "method_order":
            "odd_rep=HARMONIC->DATA;even_rep=DATA->HARMONIC",

        "regime_order":
            "deterministic_rotated_blocks",

        "recovery_between_methods_s":
            2.0,

        "transport":
            "A8_Ethernet",

        "wireless_application_payload":
            False,

        "replay_sha256":
            base.EXPECTED_REPLAY_SHA256,
    }

    (
        out_root
        / "paired_campaign_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        )
    )




    base.preflight_health()





    print()
    print(
        "=== STAGING HARMONIC INPUTS ==="
    )

    base.REGIMES = METHODS[
        "HARMONIC"
    ]

    base.stage_inputs(
        input_root,
        replay,
        node_map,
    )

    print()
    print(
        "=== STAGING DATA-MSGA INPUTS ==="
    )

    base.REGIMES = METHODS[
        "DATA_MSGA"
    ]

    base.stage_inputs(
        input_root,
        replay,
        node_map,
    )

    print()
    print(
        "=== PAIRED CAMPAIGN SCHEDULE ==="
    )

    counter = 0

    for rep in range(
        1,
        args.reps + 1,
    ):
        for regime in regime_order(
            rep
        ):
            counter += 1

            order = method_order(
                rep
            )

            print(
                f"pair {counter:02d}: "
                f"{regime} "
                f"rep{rep:02d} "
                f"{' -> '.join(order)}"
            )

    method_rows = []
    pair_rows = []

    total_pairs = (
        args.reps
        * len(REGIMES)
    )

    pair_index = 0

    for rep in range(
        1,
        args.reps + 1,
    ):

        for regime in regime_order(
            rep
        ):
            pair_index += 1

            order = method_order(
                rep
            )

            print()
            print(
                "#" * 72
            )

            print(
                f"PAIR "
                f"{pair_index}/{total_pairs}: "
                f"{regime} "
                f"rep{rep:02d}"
            )

            print(
                "ORDER:",
                " -> ".join(order),
            )

            print(
                "#" * 72
            )

            results = {}

            for position, method in enumerate(
                order,
                1,
            ):
                print()
                print(
                    f"METHOD "
                    f"{position}/2: "
                    f"{method}"
                )

                base.REGIMES = METHODS[
                    method
                ]

                method_root = (
                    out_root
                    / method
                )

                result = base.run_one(
                    regime,
                    rep,
                    method_root,
                )

                result = dict(
                    result
                )

                result[
                    "method"
                ] = method

                result[
                    "pair_order"
                ] = "->".join(
                    order
                )

                result[
                    "sequence_position"
                ] = position

                method_rows.append(
                    result
                )

                results[
                    method
                ] = result

                write_method_summary(
                    out_root
                    / "method_summary.csv",
                    method_rows,
                )




                time.sleep(2.0)

            pair = build_pair_row(
                regime,
                rep,
                order,
                results["HARMONIC"],
                results["DATA_MSGA"],
            )

            pair_rows.append(
                pair
            )

            write_pair_summary(
                out_root
                / "pair_summary.csv",
                pair_rows,
            )

            print()
            print(
                "PAIR RESULT:"
            )

            print(
                "H mean:",
                f'{pair["harmonic_mean_response_s"]:.6f}s'
            )

            print(
                "D mean:",
                f'{pair["data_msga_mean_response_s"]:.6f}s'
            )

            print(
                "H-D:",
                f'{pair["harmonic_minus_data_msga_s"]:+.6f}s'
            )

            print(
                "H change vs D:",
                f'{pair["harmonic_percent_change_vs_data_msga"]:+.3f}%'
            )

            print(
                "misses H/D:",
                pair["harmonic_misses"],
                "/",
                pair["data_msga_misses"],
            )


            time.sleep(1.0)

    print()
    print(
        "=" * 72
    )

    print(
        "PAIRED FIT PHYSICAL CAMPAIGN COMPLETE"
    )

    print(
        "=" * 72
    )

    print(
        "pairs:",
        len(pair_rows),
    )

    print(
        "physical replays:",
        len(method_rows),
    )

    print(
        "pair summary:",
        out_root
        / "pair_summary.csv",
    )


if __name__ == "__main__":
    main()

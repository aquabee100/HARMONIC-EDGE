from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)

import pandas as pd


def post_json(
    url: str,
    payload: dict,
    timeout: float = 60.0,
):
    raw = json.dumps(
        payload
    ).encode()

    req = urllib.request.Request(
        url,
        data=raw,
        headers={
            "Content-Type":
                "application/json"
        },
        method="POST",
    )

    with urllib.request.urlopen(
        req,
        timeout=timeout,
    ) as r:
        return json.loads(
            r.read()
        )


def parse_vector(value):
    return [
        float(x)
        for x in (
            str(value)
            .replace("[", "")
            .replace("]", "")
            .replace(",", ";")
            .split(";")
        )
        if str(x).strip()
    ]


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--predictions",
        required=True,
    )

    ap.add_argument(
        "--tasks",
        required=True,
    )

    ap.add_argument(
        "--node-map",
        required=True,
        help=(
            "JSON mapping model node id "
            "to http://host:port"
        ),
    )

    ap.add_argument(
        "--out",
        required=True,
    )

    ap.add_argument(
        "--timeout-s",
        type=float,
        default=60.0,
    )

    args = ap.parse_args()

    pred = pd.read_csv(
        args.predictions
    )

    tasks = pd.read_csv(
        args.tasks
    )

    with open(
        args.node_map,
        encoding="utf-8",
    ) as f:
        node_map = json.load(f)

    task_map = (
        tasks
        .set_index("task_id")
        .to_dict("index")
    )



    origin_arrival = float(
        tasks["arrival_s"].min()
    )

    replay_t0 = (
        time.perf_counter()
    )

    start_barrier = threading.Event()

    def run_one(r):
        task_id = int(
            r.task_id
        )

        task = task_map[
            task_id
        ]

        arrival_s = float(
            task["arrival_s"]
        )

        deadline_s = float(
            task["deadline_s"]
        )

        release_offset = (
            arrival_s
            - origin_arrival
        )

        deadline_offset = (
            deadline_s
            - origin_arrival
        )

        compute_units = sum(
            parse_vector(
                task[
                    "stage_load_units"
                ]
            )
        )

        data_vec = parse_vector(
            task[
                "data_size_mb"
            ]
        )

        payload_mb = (
            float(data_vec[0])
            if data_vec
            else 0.0
        )

        server = str(
            int(r.server)
        )

        base = (
            node_map[server]
            .rstrip("/")
        )


        start_barrier.wait()

        target = (
            replay_t0
            + release_offset
        )

        while True:
            now = (
                time.perf_counter()
            )

            remaining = (
                target - now
            )

            if remaining <= 0:
                break

            time.sleep(
                min(
                    remaining,
                    0.005,
                )
            )

        dispatch_t = (
            time.perf_counter()
        )

        dispatch_offset = (
            dispatch_t
            - replay_t0
        )

        dispatch_lag = (
            dispatch_offset
            - release_offset
        )

        request_payload = {
            "task_id":
                task_id,

            "compute_units":
                compute_units,




            "payload_padding":
                "x" * max(
                    0,
                    int(
                        payload_mb
                        * 1_000_000
                    ) - 100,
                ),
        }

        request_t0 = (
            time.perf_counter()
        )

        result = post_json(
            base + "/execute",
            request_payload,
            timeout=args.timeout_s,
        )

        completion_t = (
            time.perf_counter()
        )

        request_elapsed = (
            completion_t
            - request_t0
        )

        completion_offset = (
            completion_t
            - replay_t0
        )



        response_time = (
            completion_offset
            - release_offset
        )

        queue_wait = float(
            result.get(
                "queue_wait_s",
                0.0,
            )
        )

        compute_elapsed = float(
            result[
                "compute_elapsed_s"
            ]
        )

        worker_elapsed = float(
            result.get(
                "worker_elapsed_s",
                queue_wait
                + compute_elapsed,
            )
        )

        host_transport = max(
            0.0,
            request_elapsed
            - worker_elapsed,
        )

        met_deadline = bool(
            completion_offset
            <= deadline_offset
        )

        return {
            "task_id":
                task_id,

            "workflow_id":
                int(
                    task[
                        "workflow_id"
                    ]
                ),

            "server":
                int(server),

            "arrival_s":
                arrival_s,

            "deadline_s":
                deadline_s,

            "release_offset_s":
                release_offset,

            "deadline_offset_s":
                deadline_offset,

            "dispatch_offset_s":
                dispatch_offset,

            "dispatch_lag_s":
                dispatch_lag,

            "completion_offset_s":
                completion_offset,

            "measured_response_s":
                response_time,

            "measured_request_s":
                request_elapsed,

            "measured_queue_wait_s":
                queue_wait,

            "measured_compute_s":
                compute_elapsed,

            "measured_worker_s":
                worker_elapsed,

            "measured_host_transport_s":
                host_transport,

            "payload_mb":
                payload_mb,

            "compute_units":
                compute_units,

            "measured_met_deadline":
                met_deadline,

            "checksum":
                int(
                    result["checksum"]
                ),
        }



    with ThreadPoolExecutor(
        max_workers=len(pred)
    ) as pool:

        futures = [
            pool.submit(
                run_one,
                r,
            )
            for r in pred.itertuples(
                index=False
            )
        ]



        start_barrier.set()

        rows = []

        for f in as_completed(
            futures
        ):
            rows.append(
                f.result()
            )

    out = pd.DataFrame(
        rows
    ).sort_values(
        [
            "release_offset_s",
            "task_id",
        ]
    )

    out.to_csv(
        args.out,
        index=False,
    )

    print(
        args.out
    )

    print(
        "tasks:",
        len(out)
    )

    print(
        "misses:",
        int(
            (
                ~out[
                    "measured_met_deadline"
                ]
            ).sum()
        ),
    )

    print(
        "miss rate:",
        f"{(
            ~out[
                'measured_met_deadline'
            ]
        ).mean():.6f}",
    )

    print(
        "mean response:",
        f"{out[
            'measured_response_s'
        ].mean():.6f} s",
    )

    print(
        "p95 response:",
        f"{out[
            'measured_response_s'
        ].quantile(.95):.6f} s",
    )

    print(
        "mean queue:",
        f"{out[
            'measured_queue_wait_s'
        ].mean():.6f} s",
    )

    print(
        "mean compute:",
        f"{out[
            'measured_compute_s'
        ].mean():.6f} s",
    )

    print(
        "max dispatch lag:",
        f"{out[
            'dispatch_lag_s'
        ].max():.6f} s",
    )


if __name__ == "__main__":
    main()

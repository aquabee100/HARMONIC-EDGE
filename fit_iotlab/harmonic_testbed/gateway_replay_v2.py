from __future__ import annotations

import argparse
import csv
import json
import socket
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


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


def post_json(url, payload, timeout=30.0):
    raw = json.dumps(payload).encode()

    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def warmup(node_map):
    print("warming physical endpoints...")

    for model, base in sorted(node_map.items()):
        try:
            urllib.request.urlopen(
                base.rstrip("/") + "/health",
                timeout=5,
            ).read()

            post_json(
                base.rstrip("/") + "/execute",
                {
                    "task_id": -1000 - int(model),
                    "compute_units": 0.01,
                },
                timeout=10,
            )

            print("warm:", model, "OK")

        except Exception as e:
            print("warm:", model, "ERROR", e)
            raise


def coordinator_barrier(port):
    server = socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
    )

    server.setsockopt(
        socket.SOL_SOCKET,
        socket.SO_REUSEADDR,
        1,
    )

    server.settimeout(30.0)

    server.bind(
        ("0.0.0.0", port)
    )

    server.listen(1)

    print(
        f"BARRIER coordinator listening port={port}",
        flush=True,
    )

    conn = None

    try:
        conn, addr = server.accept()

        conn.settimeout(30.0)

        print(
            f"BARRIER follower connected from={addr}",
            flush=True,
        )

        data = b""

        while not data.endswith(b"\n"):
            chunk = conn.recv(64)

            if not chunk:
                raise RuntimeError(
                    "follower disconnected before READY"
                )

            data += chunk

        msg = data.strip()

        print(
            f"BARRIER received={msg!r}",
            flush=True,
        )

        if msg != b"READY":
            raise RuntimeError(
                f"expected READY, got {msg!r}"
            )

        conn.sendall(b"GO\n")

        print(
            "BARRIER GO sent",
            flush=True,
        )

        return time.perf_counter()

    finally:
        if conn is not None:
            conn.close()

        server.close()


def follower_barrier(host, port):
    deadline = (
        time.monotonic()
        + 30.0
    )

    sock = None

    while time.monotonic() < deadline:
        candidate = socket.socket(
            socket.AF_INET,
            socket.SOCK_STREAM,
        )

        candidate.settimeout(1.0)

        try:
            candidate.connect(
                (host, port)
            )

            sock = candidate
            break

        except OSError:
            candidate.close()
            time.sleep(0.1)

    if sock is None:
        raise TimeoutError(
            f"could not connect to coordinator {host}:{port}"
        )

    try:
        sock.settimeout(30.0)

        print(
            f"BARRIER connected to {host}:{port}",
            flush=True,
        )

        sock.sendall(b"READY\n")

        print(
            "BARRIER READY sent",
            flush=True,
        )

        data = b""

        while not data.endswith(b"\n"):
            chunk = sock.recv(64)

            if not chunk:
                raise RuntimeError(
                    "coordinator disconnected before GO"
                )

            data += chunk

        msg = data.strip()

        print(
            f"BARRIER received={msg!r}",
            flush=True,
        )

        if msg != b"GO":
            raise RuntimeError(
                f"expected GO, got {msg!r}"
            )

        return time.perf_counter()

    finally:
        sock.close()


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--tasks", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--node-map", required=True)
    ap.add_argument("--origin-model", type=int, required=True)
    ap.add_argument(
        "--role",
        choices=["coordinator", "follower"],
        required=True,
    )
    ap.add_argument(
        "--barrier-host",
        default="10.0.12.1",
    )
    ap.add_argument(
        "--barrier-port",
        type=int,
        default=19090,
    )
    ap.add_argument("--out", required=True)

    args = ap.parse_args()

    with open(
        args.node_map,
        encoding="utf-8",
    ) as f:
        node_map = json.load(f)

    with open(
        args.tasks,
        newline="",
        encoding="utf-8",
    ) as f:
        tasks = list(
            csv.DictReader(f)
        )

    with open(
        args.predictions,
        newline="",
        encoding="utf-8",
    ) as f:
        predictions = list(
            csv.DictReader(f)
        )

    pred_map = {
        int(r["task_id"]): r
        for r in predictions
    }

    global_tmin = min(
        float(r["arrival_s"])
        for r in tasks
    )

    local_tasks = [
        r for r in tasks
        if int(r["origin"])
        == args.origin_model
    ]

    print(
        "origin model:",
        args.origin_model,
    )
    print(
        "local tasks:",
        len(local_tasks),
    )

    warmup(node_map)

    start_event = threading.Event()
    shared = {"t0": None}

    def run_one(task):
        task_id = int(
            task["task_id"]
        )

        pred = pred_map[
            task_id
        ]

        server = str(
            int(pred["server"])
        )

        base = (
            node_map[server]
            .rstrip("/")
        )

        arrival_s = float(
            task["arrival_s"]
        )

        deadline_s = float(
            task["deadline_s"]
        )

        release_offset = (
            arrival_s
            - global_tmin
        )

        deadline_offset = (
            deadline_s
            - global_tmin
        )

        compute_units = sum(
            parse_vector(
                task[
                    "stage_load_units"
                ]
            )
        )

        data = parse_vector(
            task["data_size_mb"]
        )

        payload_mb = (
            data[0]
            if data
            else 0.0
        )

        start_event.wait()

        target = (
            shared["t0"]
            + release_offset
        )

        while True:
            remaining = (
                target
                - time.perf_counter()
            )

            if remaining <= 0:
                break

            time.sleep(
                min(
                    remaining,
                    0.002,
                )
            )

        dispatch_t = (
            time.perf_counter()
        )

        dispatch_offset = (
            dispatch_t
            - shared["t0"]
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
        )

        completion_t = (
            time.perf_counter()
        )

        completion_offset = (
            completion_t
            - shared["t0"]
        )

        request_elapsed = (
            completion_t
            - request_t0
        )

        queue_wait = float(
            result["queue_wait_s"]
        )

        compute_elapsed = float(
            result[
                "compute_elapsed_s"
            ]
        )

        worker_elapsed = float(
            result[
                "worker_elapsed_s"
            ]
        )

        return {
            "task_id":
                task_id,

            "origin_model":
                args.origin_model,

            "server":
                int(server),

            "release_offset_s":
                release_offset,

            "dispatch_offset_s":
                dispatch_offset,

            "dispatch_lag_s":
                dispatch_offset
                - release_offset,

            "completion_offset_s":
                completion_offset,

            "measured_response_s":
                completion_offset
                - release_offset,

            "measured_request_s":
                request_elapsed,

            "measured_queue_wait_s":
                queue_wait,

            "measured_compute_s":
                compute_elapsed,

            "measured_worker_s":
                worker_elapsed,

            "measured_outside_worker_s":
                max(
                    0.0,
                    request_elapsed
                    - worker_elapsed,
                ),

            "payload_mb":
                payload_mb,

            "compute_units":
                compute_units,

            "measured_met_deadline":
                completion_offset
                <= deadline_offset,
        }



    if args.role == "coordinator":
        barrier_t0 = coordinator_barrier(
            args.barrier_port
        )
    else:
        barrier_t0 = follower_barrier(
            args.barrier_host,
            args.barrier_port,
        )




    shared["t0"] = barrier_t0 + 2.0

    start_event.set()

    print(
        "BARRIER complete; replay begins in 2.000 s",
        flush=True,
    )

    with ThreadPoolExecutor(
        max_workers=max(
            1,
            len(local_tasks),
        )
    ) as pool:

        futures = [
            pool.submit(
                run_one,
                task,
            )
            for task in local_tasks
        ]

        print(
            "task threads prepared",
            flush=True,
        )

        rows = [
            f.result()
            for f in as_completed(
                futures
            )
        ]

    rows.sort(
        key=lambda r: r["task_id"]
    )

    fields = list(
        rows[0].keys()
    )

    with open(
        args.out,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        w.writeheader()
        w.writerows(rows)

    misses = sum(
        not r[
            "measured_met_deadline"
        ]
        for r in rows
    )

    print()
    print("output:", args.out)
    print("tasks:", len(rows))
    print("misses:", misses)
    print(
        "max dispatch lag:",
        max(
            r["dispatch_lag_s"]
            for r in rows
        ),
    )
    print(
        "mean outside worker:",
        sum(
            r[
                "measured_outside_worker_s"
            ]
            for r in rows
        ) / len(rows),
    )


if __name__ == "__main__":
    main()

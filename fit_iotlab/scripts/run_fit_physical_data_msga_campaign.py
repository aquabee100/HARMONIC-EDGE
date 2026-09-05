from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


REGIMES = {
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
}

COMPUTE_IPS = {
    2: "10.0.12.3",
    3: "10.0.12.4",
    4: "10.0.12.7",
    5: "10.0.12.8",
    6: "10.0.12.11",
    7: "10.0.12.14",
}

GATEWAY0 = "root@node-a8-1"
GATEWAY1 = "root@node-a8-17"

REMOTE_DIR = "/root/harmonic_replay"

COORD_PID = "/tmp/harmonic_campaign_coordinator.pid"
FOLLOW_PID = "/tmp/harmonic_campaign_follower.pid"

EXPECTED_REPLAY_SHA256 = (
    "5a245cd4904d830d8c169c1d67c9b00d"
    "6308d93e30c0ef243237a4b4de7c8d84"
)


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def run(
    args,
    *,
    timeout=60,
    check=True,
    capture=True,
):
    cp = subprocess.run(
        args,
        text=True,
        capture_output=capture,
        timeout=timeout,
    )

    if check and cp.returncode != 0:
        raise RuntimeError(
            "command failed\n"
            f"command: {' '.join(args)}\n"
            f"rc: {cp.returncode}\n"
            f"stdout:\n{cp.stdout or ''}\n"
            f"stderr:\n{cp.stderr or ''}"
        )

    return cp


def ssh(
    host,
    command,
    *,
    timeout=60,
    check=True,
):
    return run(
        [
            "ssh",
            "-n",
            host,
            command,
        ],
        timeout=timeout,
        check=check,
        capture=True,
    )


def scp_to(
    local_path,
    host,
    remote_path,
):
    run(
        [
            "scp",
            str(local_path),
            f"{host}:{remote_path}",
        ],
        timeout=30,
    )


def scp_from(
    host,
    remote_path,
    local_path,
):
    run(
        [
            "scp",
            f"{host}:{remote_path}",
            str(local_path),
        ],
        timeout=30,
    )


def percentile(values, q):
    x = sorted(values)

    if not x:
        return float("nan")

    if len(x) == 1:
        return x[0]

    pos = (
        (len(x) - 1)
        * q
    )

    lo = math.floor(pos)
    hi = math.ceil(pos)

    if lo == hi:
        return x[lo]

    return (
        x[lo]
        + (
            x[hi]
            - x[lo]
        )
        * (pos - lo)
    )


def parse_bool(value):
    return (
        str(value)
        .strip()
        .lower()
        in (
            "true",
            "1",
            "yes",
        )
    )


def kill_pidfile(
    host,
    pidfile,
):
    ssh(
        host,
        f'''
if [ -f "{pidfile}" ]; then
    PID="$(cat "{pidfile}")"
    kill "$PID" 2>/dev/null || true
    rm -f "{pidfile}"
fi
''',
        timeout=15,
        check=False,
    )


def preflight_health():
    print()
    print(
        "=== PHYSICAL WORKER HEALTH ==="
    )

    for model, ip in COMPUTE_IPS.items():
        url = (
            f"http://{ip}:8088/health"
        )

        t0 = time.perf_counter()

        with urllib.request.urlopen(
            url,
            timeout=5,
        ) as r:
            body = (
                r.read()
                .decode()
            )

        elapsed = (
            time.perf_counter()
            - t0
        )

        print(
            f"model={model} "
            f"ip={ip} "
            f"{body} "
            f"{elapsed:.4f}s"
        )


def stage_inputs(
    input_root,
    replay_path,
    node_map_path,
):
    print()
    print(
        "=== STAGING GATEWAYS ==="
    )

    required = [
        replay_path,
        node_map_path,
    ]

    for cfg in REGIMES.values():
        required.append(
            input_root
            / cfg["tasks"]
        )
        required.append(
            input_root
            / cfg["predictions"]
        )

    for p in required:
        if not p.exists():
            raise FileNotFoundError(
                str(p)
            )

    replay_hash = sha256_file(
        replay_path
    )

    print(
        "replay sha256:",
        replay_hash,
    )

    if (
        replay_hash
        != EXPECTED_REPLAY_SHA256
    ):
        raise RuntimeError(
            "Replay implementation does "
            "not match validated prototype."
        )

    for host in [
        GATEWAY0,
        GATEWAY1,
    ]:
        print(
            "staging:",
            host,
        )

        ssh(
            host,
            f'mkdir -p "{REMOTE_DIR}"',
            timeout=20,
        )

        scp_to(
            replay_path,
            host,
            (
                REMOTE_DIR
                + "/gateway_replay_v2.py"
            ),
        )

        scp_to(
            node_map_path,
            host,
            (
                REMOTE_DIR
                + "/node_map_fit_ip.json"
            ),
        )

        for cfg in REGIMES.values():
            for key in [
                "tasks",
                "predictions",
            ]:
                name = cfg[key]

                scp_to(
                    input_root / name,
                    host,
                    REMOTE_DIR
                    + "/"
                    + name,
                )

        cp = ssh(
            host,
            (
                "sha256sum "
                f"{REMOTE_DIR}/"
                "gateway_replay_v2.py"
            ),
        )

        remote_hash = (
            cp.stdout
            .strip()
            .split()[0]
        )

        if (
            remote_hash
            != EXPECTED_REPLAY_SHA256
        ):
            raise RuntimeError(
                "Remote replay hash "
                f"mismatch on {host}"
            )

        print(
            host,
            "replay hash OK",
        )


def wait_for_listening(
    log_path,
):
    cmd = f'''
for i in $(seq 1 35); do
    if grep -q \
      "BARRIER coordinator listening" \
      "{log_path}" 2>/dev/null; then
        exit 0
    fi

    if [ -f "{COORD_PID}" ]; then
        PID="$(cat "{COORD_PID}")"

        if ! kill -0 "$PID" \
          2>/dev/null; then
            cat "{log_path}" \
              2>/dev/null || true
            exit 3
        fi
    fi

    sleep 1
done

cat "{log_path}" \
  2>/dev/null || true

exit 4
'''

    return ssh(
        GATEWAY0,
        cmd,
        timeout=45,
        check=False,
    )


def wait_for_coordinator(
    remote_csv,
    remote_log,
):
    cmd = f'''
for i in $(seq 1 90); do
    if [ -s "{remote_csv}" ] && \
       grep -q "^output:" \
       "{remote_log}" \
       2>/dev/null; then
        exit 0
    fi

    if [ -f "{COORD_PID}" ]; then
        PID="$(cat "{COORD_PID}")"

        if ! kill -0 "$PID" \
          2>/dev/null; then
            cat "{remote_log}" \
              2>/dev/null || true
            exit 3
        fi
    fi

    sleep 1
done

cat "{remote_log}" \
  2>/dev/null || true

exit 4
'''

    return ssh(
        GATEWAY0,
        cmd,
        timeout=100,
        check=False,
    )


def merge_results(
    origin0_path,
    origin1_path,
    merged_path,
):
    rows = []

    for p in [
        origin0_path,
        origin1_path,
    ]:
        with p.open(
            newline="",
            encoding="utf-8",
        ) as f:
            rows.extend(
                csv.DictReader(f)
            )

    rows.sort(
        key=lambda r:
            int(r["task_id"])
    )

    ids = [
        int(r["task_id"])
        for r in rows
    ]

    if len(rows) != 30:
        raise RuntimeError(
            f"expected 30 tasks, got {len(rows)}"
        )

    if len(set(ids)) != 30:
        raise RuntimeError(
            "duplicate task IDs"
        )

    if ids != list(range(30)):
        raise RuntimeError(
            f"unexpected task IDs: {ids}"
        )

    with merged_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)

    response = [
        float(
            r[
                "measured_response_s"
            ]
        )
        for r in rows
    ]

    queue = [
        float(
            r[
                "measured_queue_wait_s"
            ]
        )
        for r in rows
    ]

    compute = [
        float(
            r[
                "measured_compute_s"
            ]
        )
        for r in rows
    ]

    outside = [
        float(
            r[
                "measured_outside_worker_s"
            ]
        )
        for r in rows
    ]

    dispatch = [
        float(
            r[
                "dispatch_lag_s"
            ]
        )
        for r in rows
    ]

    misses = sum(
        not parse_bool(
            r[
                "measured_met_deadline"
            ]
        )
        for r in rows
    )

    origin_means = {}

    for origin in [0, 1]:
        x = [
            float(
                r[
                    "measured_response_s"
                ]
            )
            for r in rows
            if int(
                r["origin_model"]
            ) == origin
        ]

        origin_means[
            origin
        ] = (
            sum(x) / len(x)
        )

    return {
        "tasks":
            len(rows),

        "misses":
            misses,

        "miss_rate":
            misses / len(rows),

        "mean_response_s":
            sum(response)
            / len(response),

        "p95_response_s":
            percentile(
                response,
                0.95,
            ),

        "mean_queue_s":
            sum(queue)
            / len(queue),

        "max_queue_s":
            max(queue),

        "mean_compute_s":
            sum(compute)
            / len(compute),

        "mean_outside_worker_s":
            sum(outside)
            / len(outside),

        "p95_outside_worker_s":
            percentile(
                outside,
                0.95,
            ),

        "max_dispatch_lag_s":
            max(dispatch),

        "origin0_mean_response_s":
            origin_means[0],

        "origin1_mean_response_s":
            origin_means[1],
    }


def run_one(
    regime,
    rep,
    out_root,
):
    cfg = REGIMES[
        regime
    ]

    run_dir = (
        out_root
        / regime
        / f"rep{rep:02d}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    merged_path = (
        run_dir
        / "merged.csv"
    )

    summary_path = (
        run_dir
        / "summary.json"
    )


    if (
        merged_path.exists()
        and summary_path.exists()
    ):
        print(
            "SKIP already complete:",
            regime,
            rep,
        )

        return json.loads(
            summary_path.read_text()
        )

    tag = (
        f"{regime}_"
        f"rep{rep:02d}"
    )

    remote_o0 = (
        REMOTE_DIR
        + f"/{tag}_origin0.csv"
    )

    remote_o1 = (
        REMOTE_DIR
        + f"/{tag}_origin1.csv"
    )

    coord_log = (
        f"/tmp/"
        f"harmonic_{tag}_"
        f"coordinator.log"
    )

    print()
    print(
        "=" * 68
    )
    print(
        f"RUN {tag}"
    )
    print(
        "=" * 68
    )

    start_wall = (
        time.perf_counter()
    )

    kill_pidfile(
        GATEWAY0,
        COORD_PID,
    )

    kill_pidfile(
        GATEWAY1,
        FOLLOW_PID,
    )

    try:

        ssh(
            GATEWAY0,
            (
                f'rm -f "{remote_o0}" '
                f'"{coord_log}"'
            ),
            timeout=15,
        )

        ssh(
            GATEWAY1,
            (
                f'rm -f "{remote_o1}"'
            ),
            timeout=15,
        )

        coord_cmd = f'''
cd "{REMOTE_DIR}"

nohup python3 -u \
  gateway_replay_v2.py \
  --tasks "{cfg["tasks"]}" \
  --predictions "{cfg["predictions"]}" \
  --node-map node_map_fit_ip.json \
  --origin-model 0 \
  --role coordinator \
  --barrier-port 19090 \
  --out "{Path(remote_o0).name}" \
  </dev/null \
  >"{coord_log}" \
  2>&1 &

PID=$!
echo "$PID" >"{COORD_PID}"
echo "$PID"
'''

        cp = ssh(
            GATEWAY0,
            coord_cmd,
            timeout=20,
        )

        print(
            "coordinator pid:",
            cp.stdout.strip(),
        )

        ready = wait_for_listening(
            coord_log
        )

        if ready.returncode != 0:
            raise RuntimeError(
                "coordinator never reached "
                "barrier listening state\n"
                + (
                    ready.stdout
                    or ""
                )
                + (
                    ready.stderr
                    or ""
                )
            )

        print(
            "coordinator barrier ready"
        )

        follower_cmd = f'''
cd "{REMOTE_DIR}"

echo $$ >"{FOLLOW_PID}"

exec python3 -u \
  gateway_replay_v2.py \
  --tasks "{cfg["tasks"]}" \
  --predictions "{cfg["predictions"]}" \
  --node-map node_map_fit_ip.json \
  --origin-model 1 \
  --role follower \
  --barrier-host 10.0.12.1 \
  --barrier-port 19090 \
  --out "{Path(remote_o1).name}"
'''

        follower = ssh(
            GATEWAY1,
            follower_cmd,
            timeout=90,
            check=False,
        )

        (
            run_dir
            / "follower.log"
        ).write_text(
            (
                follower.stdout
                or ""
            )
            + (
                follower.stderr
                or ""
            )
        )

        if follower.returncode != 0:
            raise RuntimeError(
                "follower failed\n"
                + (
                    follower.stdout
                    or ""
                )
                + (
                    follower.stderr
                    or ""
                )
            )

        print(
            "follower complete"
        )

        coord_wait = (
            wait_for_coordinator(
                remote_o0,
                coord_log,
            )
        )

        coord_text = ssh(
            GATEWAY0,
            f'cat "{coord_log}"',
            timeout=20,
            check=False,
        )

        (
            run_dir
            / "coordinator.log"
        ).write_text(
            (
                coord_text.stdout
                or ""
            )
            + (
                coord_text.stderr
                or ""
            )
        )

        if (
            coord_wait.returncode
            != 0
        ):
            raise RuntimeError(
                "coordinator failed\n"
                + (
                    coord_wait.stdout
                    or ""
                )
                + (
                    coord_wait.stderr
                    or ""
                )
            )

        print(
            "coordinator complete"
        )

        origin0_path = (
            run_dir
            / "origin0.csv"
        )

        origin1_path = (
            run_dir
            / "origin1.csv"
        )

        scp_from(
            GATEWAY0,
            remote_o0,
            origin0_path,
        )

        scp_from(
            GATEWAY1,
            remote_o1,
            origin1_path,
        )

        summary = merge_results(
            origin0_path,
            origin1_path,
            merged_path,
        )

        summary[
            "regime"
        ] = regime

        summary[
            "rep"
        ] = rep

        summary[
            "wall_time_s"
        ] = (
            time.perf_counter()
            - start_wall
        )

        summary_path.write_text(
            json.dumps(
                summary,
                indent=2,
            )
        )

        print(
            "tasks:",
            summary["tasks"],
            "misses:",
            summary["misses"],
        )

        print(
            "mean response:",
            f'{summary["mean_response_s"]:.6f}',
        )

        print(
            "p95 response:",
            f'{summary["p95_response_s"]:.6f}',
        )

        print(
            "mean queue:",
            f'{summary["mean_queue_s"]:.6f}',
        )

        print(
            "mean compute:",
            f'{summary["mean_compute_s"]:.6f}',
        )

        print(
            "max dispatch lag:",
            f'{summary["max_dispatch_lag_s"]:.6f}',
        )

        return summary

    except Exception as e:
        (
            run_dir
            / "FAILED.txt"
        ).write_text(
            str(e)
        )


        cp = ssh(
            GATEWAY0,
            f'cat "{coord_log}" 2>/dev/null || true',
            timeout=20,
            check=False,
        )

        (
            run_dir
            / "coordinator_failure.log"
        ).write_text(
            (
                cp.stdout
                or ""
            )
            + (
                cp.stderr
                or ""
            )
        )

        raise

    finally:
        kill_pidfile(
            GATEWAY0,
            COORD_PID,
        )

        kill_pidfile(
            GATEWAY1,
            FOLLOW_PID,
        )


def schedule_for(reps):
    base = [
        "nominal",
        "tight",
        "very_tight",
    ]

    schedule = []

    for rep in range(
        1,
        reps + 1,
    ):
        shift = (
            (rep - 1)
            % len(base)
        )

        order = (
            base[shift:]
            + base[:shift]
        )

        for regime in order:
            schedule.append(
                (regime, rep)
            )

    return schedule


def write_campaign_summary(
    out_root,
    summaries,
):
    summaries = sorted(
        summaries,
        key=lambda r: (
            r["regime"],
            r["rep"],
        ),
    )

    path = (
        out_root
        / "campaign_summary.csv"
    )

    fields = [
        "regime",
        "rep",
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
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for row in summaries:
            writer.writerow(
                {
                    k: row[k]
                    for k in fields
                }
            )

    return path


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
        default=(
            str(
                Path.home()
                / "harmonic_campaign_inputs"
            )
        ),
    )

    ap.add_argument(
        "--replay",
        default=(
            str(
                Path.home()
                / "gateway_replay_v2.py"
            )
        ),
    )

    ap.add_argument(
        "--node-map",
        default=(
            str(
                Path.home()
                / "node_map_fit_ip.json"
            )
        ),
    )

    ap.add_argument(
        "--out-root",
        default=(
            str(
                Path.home()
                / "harmonic_campaign_results"
            )
        ),
    )

    args = ap.parse_args()

    input_root = Path(
        args.input_root
    ).expanduser()

    replay_path = Path(
        args.replay
    ).expanduser()

    node_map_path = Path(
        args.node_map
    ).expanduser()

    out_root = Path(
        args.out_root
    ).expanduser()

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    schedule = schedule_for(
        args.reps
    )

    metadata = {
        "campaign_start_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "experiment_id":
            str(
                args.experiment_id
            ),

        "site":
            "FIT_IoT_LAB_Grenoble",

        "workload_revision":
            "V2",

        "controller":
            "DATA_MSGA_registered_feasible",

        "baseline_coordinate_passes":
            2,

        "replay":
            "dual_origin_gateway_v2",

        "replay_sha256":
            EXPECTED_REPLAY_SHA256,

        "transport":
            "A8_Ethernet",

        "wireless_application_payload":
            False,

        "repetitions_per_regime":
            args.reps,

        "schedule":
            [
                {
                    "regime": r,
                    "rep": n,
                }
                for r, n in schedule
            ],
    }

    (
        out_root
        / "campaign_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        )
    )

    preflight_health()

    stage_inputs(
        input_root,
        replay_path,
        node_map_path,
    )

    summaries = []

    print()
    print(
        "=== CAMPAIGN SCHEDULE ==="
    )

    for i, (
        regime,
        rep,
    ) in enumerate(
        schedule,
        1,
    ):
        print(
            f"{i:02d}: "
            f"{regime} "
            f"rep{rep:02d}"
        )

    for index, (
        regime,
        rep,
    ) in enumerate(
        schedule,
        1,
    ):
        print()
        print(
            f"[{index}/{len(schedule)}]"
        )

        summary = run_one(
            regime,
            rep,
            out_root,
        )

        summaries.append(
            summary
        )

        write_campaign_summary(
            out_root,
            summaries,
        )


        time.sleep(1.0)

    summary_path = (
        write_campaign_summary(
            out_root,
            summaries,
        )
    )

    print()
    print(
        "=" * 68
    )
    print(
        "FIT PHYSICAL CAMPAIGN COMPLETE"
    )
    print(
        "=" * 68
    )

    print(
        "runs:",
        len(summaries),
    )

    print(
        "summary:",
        summary_path,
    )


if __name__ == "__main__":
    main()

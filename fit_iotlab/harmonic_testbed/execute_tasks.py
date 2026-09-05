from __future__ import annotations

import argparse
import json
import time
import urllib.request
import pandas as pd


def post_json(url: str, payload: dict, timeout=60):
    raw = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--node-map", required=True,
                    help="JSON mapping model node id to http://host:port")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pred = pd.read_csv(args.predictions)
    tasks = pd.read_csv(args.tasks)
    node_map = json.loads(open(args.node_map, encoding="utf-8").read())

    task_map = tasks.set_index("task_id").to_dict("index")
    rows = []

    for r in pred.itertuples(index=False):
        task = task_map[int(r.task_id)]
        compute_units = sum(
            float(x) for x in str(task["stage_load_units"]).replace("[","").replace("]","")
            .replace(",", ";").split(";") if str(x).strip()
        )
        payload_mb = float(
            str(task["data_size_mb"]).replace("[","").replace("]","")
            .replace(",", ";").split(";")[0]
        )
        server = str(int(r.server))
        base = node_map[server].rstrip("/")



        request_payload = {
            "compute_units": compute_units,
            "payload_padding": "x" * max(0, int(payload_mb * 1_000_000) - 100),
        }

        t0 = time.perf_counter()
        result = post_json(base + "/execute", request_payload)
        elapsed = time.perf_counter() - t0
        rows.append({
            "task_id": int(r.task_id),
            "server": int(r.server),
            "measured_end_to_end_s": elapsed,
            "measured_compute_s": float(result["compute_elapsed_s"]),
            "payload_mb": payload_mb,
            "measured_met_deadline": bool(elapsed <= (float(r.deadline_s) - float(r.arrival_s))),
        })

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(args.out)


if __name__ == "__main__":
    main()

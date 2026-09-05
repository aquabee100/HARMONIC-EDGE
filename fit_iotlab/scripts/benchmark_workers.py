from __future__ import annotations

import argparse
import json
import urllib.request
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node-map", required=True,
                    help="JSON mapping model node id to http://host:port")
    ap.add_argument("--capacity-multiplier", type=float, default=4.0,
                    help="queue capacity in seconds-of-work equivalent")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    node_map = json.loads(open(args.node_map, encoding="utf-8").read())
    rows = []
    for node, base in node_map.items():
        with urllib.request.urlopen(base.rstrip("/") + "/benchmark", timeout=30) as r:
            x = json.loads(r.read())
        speed = float(x["compute_units_per_s"])
        rows.append({
            "node_id": int(node),
            "compute_units_per_s": speed,
            "capacity_units": speed * args.capacity_multiplier,
        })
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(args.out)


if __name__ == "__main__":
    main()

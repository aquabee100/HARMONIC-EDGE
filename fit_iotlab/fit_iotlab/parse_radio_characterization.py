from __future__ import annotations

import argparse
import pandas as pd
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recv", required=True, help="iotlab-radio-parse recv-logs.csv")
    ap.add_argument("--node-map", required=True,
                    help="CSV columns testbed_node,model_node")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nominal-phy-mbps", type=float, default=0.25,
                    help="802.15.4 PHY nominal Mbps; effective capacity is PDR-scaled")
    args = ap.parse_args()

    recv = pd.read_csv(args.recv)
    mp = pd.read_csv(args.node_map)
    mapping = dict(zip(mp.testbed_node.astype(str), mp.model_node.astype(int)))

    recv["tx_node"] = recv["tx_node"].astype(str)
    recv["rx_node"] = recv["rx_node"].astype(str)
    recv = recv[recv.tx_node.isin(mapping) & recv.rx_node.isin(mapping)].copy()
    recv["ok"] = ((recv["lqi"] > 0) & (recv["rssi"] != 0)).astype(int)

    rows = []
    for (tx, rx), g in recv.groupby(["tx_node", "rx_node"]):
        if tx == rx:
            continue
        rows.append({
            "u": mapping[tx],
            "v": mapping[rx],
            "throughput_mbps": args.nominal_phy_mbps,
            "pdr": float(g.ok.mean()),
            "rssi_dbm": float(g.loc[g.ok == 1, "rssi"].mean()) if g.ok.any() else -120.0,
            "lqi": float(g.loc[g.ok == 1, "lqi"].mean()) if g.ok.any() else 0.0,
        })

    df = pd.DataFrame(rows)


    out_rows = []
    seen = set()
    for r in df.itertuples(index=False):
        a, b = sorted((int(r.u), int(r.v)))
        if (a, b) in seen:
            continue
        seen.add((a, b))
        pair = df[
            ((df.u == a) & (df.v == b)) | ((df.u == b) & (df.v == a))
        ]
        out_rows.append({
            "u": a, "v": b,
            "throughput_mbps": float(pair.throughput_mbps.min()),
            "pdr": float(pair.pdr.min()),
            "rssi_dbm": float(pair.rssi_dbm.min()),
            "lqi": float(pair.lqi.min()),
        })
    pd.DataFrame(out_rows).to_csv(args.out, index=False)
    print(args.out)


if __name__ == "__main__":
    main()

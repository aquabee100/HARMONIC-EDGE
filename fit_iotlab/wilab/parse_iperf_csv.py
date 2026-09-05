from __future__ import annotations

import argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="CSV: u,v,throughput_mbps,pdr[,rtt_ms]")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.input)
    required = {"u", "v", "throughput_mbps", "pdr"}
    if not required.issubset(df.columns):
        raise SystemExit(f"missing {sorted(required.difference(df.columns))}")
    df.to_csv(args.out, index=False)
    print(args.out)


if __name__ == "__main__":
    main()

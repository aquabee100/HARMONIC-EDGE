"""Merge Stage 5D confirmatory shards without duplicate run keys."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from harmonic_coop.registered_environment import require_registered_environment

KEYS = {
    "summary": ["scale","seed","method","config_hash"],
    "strata": ["scale","seed","method","stratum","config_hash"],
    "priority": ["scale","seed","method","priority","config_hash"],
}

def kind(name: str) -> str:
    if name.endswith("_strata.csv"): return "strata"
    if name.endswith("_priority.csv"): return "priority"
    return "summary"

def main():
    require_registered_environment("stage5d_merge_shards.py")
    ap=argparse.ArgumentParser()
    ap.add_argument("inputs",nargs="+")
    ap.add_argument("--output-dir",required=True)
    args=ap.parse_args()
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    grouped={}
    for folder in args.inputs:
        for path in Path(folder).glob("stage5d_*.csv"):
            if path.name == "stage5d_errors.csv":
                continue
            grouped.setdefault(path.name,[]).append(pd.read_csv(path))
    for name,parts in grouped.items():
        df=pd.concat(parts,ignore_index=True)
        k=KEYS[kind(name)]
        if df.duplicated(k).any():
            dup=df[df.duplicated(k,keep=False)][k]
            raise RuntimeError(f"duplicate keys while merging {name}: {dup.head().to_dict('records')}")
        df=df.sort_values(k).reset_index(drop=True)
        df.to_csv(out/name,index=False)
        print(name,len(df))

if __name__=="__main__": main()

"""Analyze the six-seed-pair Stage 5D SWaT validation pilot."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from harmonic_coop.registered_environment import require_registered_environment


def rel(h, p):
    return (h - p) / p if abs(p) > 1e-12 else np.nan


def main():
    require_registered_environment("stage5d_analyze_validation.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="stage5d_validation")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    root = Path(args.input_dir)
    df = pd.read_csv(root / "stage5d_validation.csv")
    expected = {(s, seed, m) for s in ("N30","N60") for seed in (610,611,612) for m in ("particular","harmonic")}
    actual = set(zip(df.scale, df.seed.astype(int), df.method))
    if actual != expected or len(df) != 12:
        raise RuntimeError(f"validation campaign incomplete: rows={len(df)}, missing={expected-actual}, extra={actual-expected}")
    if df[["config_hash","core_hash","adapter_hash"]].nunique().max() != 1:
        raise RuntimeError("mixed hashes in validation campaign")
    if (df[["capacity_violations","workflow_violations"]].to_numpy() != 0).any():
        raise RuntimeError("validation feasibility violations found")

    lines = [
        "# HARMONIC-COOP Stage 5D SWaT Validation Pilot",
        "",
        f"- Demand scale: {df.demand_scale.iloc[0]:g}",
        f"- Config hash: `{df.config_hash.iloc[0]}`",
        f"- Core hash: `{df.core_hash.iloc[0]}`",
        f"- Adapter hash: `{df.adapter_hash.iloc[0]}`",
        "- Runs: 12/12",
        "- Feasibility violations: 0",
        "",
        "| Scale | Failure difference | p95 change | Network-delay change | Validation gate |",
        "|---|---:|---:|---:|---:|",
    ]
    overall = True
    for scale in ("N30","N60"):
        d = df[df.scale == scale].set_index(["seed","method"])
        fail=[]; p95=[]; net=[]
        for seed in (610,611,612):
            p=d.loc[(seed,"particular")]; h=d.loc[(seed,"harmonic")]
            fail.append(float(h.deadline_miss_rate-p.deadline_miss_rate))
            p95.append(rel(float(h.p95_latency),float(p.p95_latency)))
            net.append(rel(float(h.mean_network_delay),float(p.mean_network_delay)))

        gate = (np.mean(fail) <= 0.02 and np.mean(p95) <= 0.05 and sum(x < 0 for x in net) >= 2)
        overall &= gate
        lines.append(f"| {scale} | {100*np.mean(fail):+.3f} pp | {100*np.mean(p95):+.3f}% | {100*np.mean(net):+.3f}% | {'PASS' if gate else 'FAIL'} |")
    lines += ["", "## Pilot gate", "", f"**{'PASS' if overall else 'FAIL'}**", "", "The pilot gate is not a confirmatory significance test. It only determines whether the untouched 30-seed campaign may proceed without retuning."]
    out = Path(args.output) if args.output else root / "STAGE5D_VALIDATION_REPORT.md"
    out.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(out)
    print(f"Stage 5D validation gate: {'PASS' if overall else 'FAIL'}")

if __name__ == "__main__":
    main()

"""Confirmatory paired analysis for the frozen Stage 5D SWaT replay."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from harmonic_coop.registered_environment import require_registered_environment

SEEDS=tuple(range(700,730))
METHODS=("particular","harmonic")
SCALES=("N30","N60")


def bootstrap_ci(values, seed=20260723, n=20000):
    x=np.asarray(values,float)
    rng=np.random.default_rng(seed)
    means=np.empty(n)
    for i in range(n):
        means[i]=np.mean(x[rng.integers(0,len(x),len(x))])
    return tuple(float(v) for v in np.percentile(means,[2.5,97.5]))


def safe_wilcoxon_less(values):
    x=np.asarray(values,float)
    x=x[np.isfinite(x)]
    if len(x)==0 or np.allclose(x,0): return 1.0
    return float(wilcoxon(x,alternative="less",zero_method="wilcox").pvalue)


def holm(pvals):
    p=np.asarray(pvals,float); order=np.argsort(p); out=np.empty(len(p)); running=0.0
    for rank,idx in enumerate(order):
        running=max(running,min(1.0,(len(p)-rank)*p[idx])); out[idx]=running
    return out.tolist()


def rel(h,p):
    return (h-p)/p if abs(p)>1e-12 else np.nan


def paired_arrays(df, scale, metric, relative=False):
    d=df[df.scale==scale].set_index(["seed","method"])
    vals=[]
    for seed in SEEDS:
        p=float(d.loc[(seed,"particular"),metric]); h=float(d.loc[(seed,"harmonic"),metric])
        vals.append(rel(h,p) if relative else h-p)
    return np.asarray(vals,float)


def main():
    require_registered_environment("stage5d_analyze_confirmatory.py")
    ap=argparse.ArgumentParser()
    ap.add_argument("--input-dir",default="stage5d_confirmatory_merged")
    ap.add_argument("--output",default=None)
    args=ap.parse_args()
    root=Path(args.input_dir)
    summaries=[]
    for scale in SCALES:
        path=root/f"stage5d_{scale}.csv"
        if not path.exists(): raise FileNotFoundError(path)
        summaries.append(pd.read_csv(path))
    df=pd.concat(summaries,ignore_index=True)
    if "status" in df and not (df.status=="ok").all():
        bad=df[df.status!="ok"]
        raise RuntimeError(f"confirmatory campaign contains {len(bad)} failed rows")
    expected={(s,seed,m) for s in SCALES for seed in SEEDS for m in METHODS}
    actual=set(zip(df.scale,df.seed.astype(int),df.method))
    if len(df)!=120 or actual!=expected:
        raise RuntimeError(f"incomplete campaign: rows={len(df)}, missing={len(expected-actual)}, extra={len(actual-expected)}")
    if df[["config_hash","core_hash","adapter_hash"]].nunique().max()!=1:
        raise RuntimeError("mixed configuration/core/adapter hashes")
    if (df[["capacity_violations","workflow_violations"]].to_numpy()!=0).any():
        raise RuntimeError("feasibility violation counts are nonzero")
    max_cap=float(df.max_capacity_violation.max()); max_wf=float(df.max_workflow_violation.max()); max_eq=float(df.max_equality_violation.max())
    if max(max_cap,max_wf,max_eq)>2e-6:
        raise RuntimeError(f"feasibility residual gate failed: cap={max_cap}, wf={max_wf}, eq={max_eq}")

    result=[]; raw_p=[]
    for scale in SCALES:
        fail=paired_arrays(df,scale,"deadline_miss_rate",False)
        p95=paired_arrays(df,scale,"p95_latency",True)
        net=paired_arrays(df,scale,"mean_network_delay",True)
        raw_p.extend([safe_wilcoxon_less(p95),safe_wilcoxon_less(net)])
        result.append((scale,fail,p95,net))
    adjusted=holm(raw_p)

    lines=[
        "# HARMONIC-COOP Stage 5D — SWaT Confirmatory Report","",
        f"- Runs: {len(df)}/120",
        f"- Demand scale: {df.demand_scale.iloc[0]:g}",
        f"- Config hash: `{df.config_hash.iloc[0]}`",
        f"- Core hash: `{df.core_hash.iloc[0]}`",
        f"- Adapter hash: `{df.adapter_hash.iloc[0]}`",
        f"- Maximum capacity violation: {max_cap:.3e}",
        f"- Maximum workflow violation: {max_wf:.3e}",
        f"- Maximum equality residual: {max_eq:.3e}","",
        "| Scale | Failure difference | p95 change | Network-delay change |",
        "|---|---:|---:|---:|",
    ]
    overall=True; summary={}; j=0
    for scale,fail,p95,net in result:
        fail_ci=bootstrap_ci(fail); p95_ci=bootstrap_ci(p95); net_ci=bootstrap_ci(net)
        p95_p=adjusted[j]; net_p=adjusted[j+1]; j+=2
        noninferior=fail_ci[1]<=0.01
        p95_sup=np.mean(p95)<0 and p95_p<0.05
        net_sup=np.mean(net)<0 and net_p<0.05
        gate=bool(noninferior and p95_sup and net_sup); overall &= gate
        lines.append(f"| {scale} | {100*np.mean(fail):+.3f} pp | {100*np.mean(p95):+.3f}% | {100*np.mean(net):+.3f}% |")
        lines += ["",f"### {scale}","",
            f"- Failure difference: {100*np.mean(fail):+.3f} pp, 95% CI [{100*fail_ci[0]:+.3f}, {100*fail_ci[1]:+.3f}] pp.",
            f"- p95 change: {100*np.mean(p95):+.3f}%, 95% CI [{100*p95_ci[0]:+.3f}%, {100*p95_ci[1]:+.3f}%], Holm p={p95_p:.4g}.",
            f"- Network-delay change: {100*np.mean(net):+.3f}%, 95% CI [{100*net_ci[0]:+.3f}%, {100*net_ci[1]:+.3f}%], Holm p={net_p:.4g}.",
            f"- Scale gate: **{'PASS' if gate else 'FAIL'}**.",""]
        summary[scale]={"failure_difference_pp":100*float(np.mean(fail)),"failure_ci_pp":[100*fail_ci[0],100*fail_ci[1]],
                        "p95_change_percent":100*float(np.mean(p95)),"p95_ci_percent":[100*p95_ci[0],100*p95_ci[1]],"p95_holm_p":p95_p,
                        "network_change_percent":100*float(np.mean(net)),"network_ci_percent":[100*net_ci[0],100*net_ci[1]],"network_holm_p":net_p,"gate_pass":gate}


    strata_files=[root/f"stage5d_{s}_strata.csv" for s in SCALES]
    if all(p.exists() for p in strata_files):
        sdf=pd.concat([pd.read_csv(p) for p in strata_files],ignore_index=True)
        lines += ["## Post-hoc operational strata","","| Scale | Stratum | Failure difference | p95 change | Network-delay change |","|---|---|---:|---:|---:|"]
        for scale in SCALES:
            for stratum in ["normal","attack","transition_or_recovery","post_attack"]:
                sub=sdf[(sdf.scale==scale)&(sdf.stratum==stratum)].set_index(["seed","method"])
                fail=[];p95=[];net=[]
                for seed in SEEDS:
                    p=sub.loc[(seed,"particular")];h=sub.loc[(seed,"harmonic")]
                    if np.isfinite(p.deadline_miss_rate) and np.isfinite(h.deadline_miss_rate): fail.append(float(h.deadline_miss_rate-p.deadline_miss_rate))
                    if np.isfinite(p.p95_latency) and np.isfinite(h.p95_latency): p95.append(rel(float(h.p95_latency),float(p.p95_latency)))
                    if np.isfinite(p.mean_network_delay) and np.isfinite(h.mean_network_delay): net.append(rel(float(h.mean_network_delay),float(p.mean_network_delay)))
                lines.append(f"| {scale} | {stratum} | {100*np.mean(fail):+.3f} pp | {100*np.mean(p95):+.3f}% | {100*np.mean(net):+.3f}% |")
        lines += [""]

    lines += ["## Confirmatory gate","",f"**{'PASS' if overall else 'FAIL'}**","",
              "The registered gate requires zero feasibility violations, failure noninferiority (upper 95% CI no greater than +1 percentage point), and significant p95-latency and mean-network-delay superiority at both scales."]
    out=Path(args.output) if args.output else root/"STAGE5D_SWAT_CONFIRMATORY_REPORT.md"
    out.write_text("\n".join(lines)+"\n",encoding="utf-8")
    (out.with_suffix(".json")).write_text(json.dumps({"runs":len(df),"overall_gate_pass":bool(overall),"max_capacity_violation":max_cap,"max_workflow_violation":max_wf,"max_equality_residual":max_eq,"scales":summary},indent=2),encoding="utf-8")
    print(out); print(f"Stage 5D SWaT confirmatory gate: {'PASS' if overall else 'FAIL'}")

if __name__=="__main__": main()

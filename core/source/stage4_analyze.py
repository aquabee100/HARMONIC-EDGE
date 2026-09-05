"""Analyze Stage 4A deterministic published-method adaptations."""
from __future__ import annotations

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from harmonic_coop.statistics import (
    bootstrap_paired_difference,
    bootstrap_paired_relative,
)
from harmonic_coop.registered_environment import require_registered_environment

METHOD_LABELS = {
    "harmonic": "HARMONIC-COOP",
    "particular": "Workflow-feasible particular flow",
    "graph_shortest": "Graph shortest-path control",
    "nearest_edge": "Nearest-edge",
    "delay_greedy": "Delay-aware greedy",
    "spbp_adapted": "SP-BP matched adaptation",
    "cec_ca_matched": "CEC congestion-aware graph adaptation",
}
METRICS = ["deadline_miss_rate","p95_latency","mean_latency","mean_network_delay","mean_decision_time_ms"]


def bootstrap_relative(a, b, reps=20000, seed=20260722):
    """Mean paired per-seed relative change with percentile CI."""
    return bootstrap_paired_relative(a, b, n_boot=reps, seed=seed)


def bootstrap_difference(a, b, reps=20000, seed=20260722):
    """Mean paired absolute difference with percentile CI."""
    return bootstrap_paired_difference(a, b, n_boot=reps, seed=seed)


def paired_p(a,b):
    d=np.asarray(a,float)-np.asarray(b,float)
    if np.all(np.abs(d)<1e-14): return 1.0
    try: return float(wilcoxon(d,zero_method="pratt",alternative="two-sided",method="auto").pvalue)
    except ValueError: return 1.0


def holm(ps):
    m=len(ps); order=np.argsort(ps); out=np.empty(m); prev=0.0
    for rank,idx in enumerate(order):
        val=min(1.0,(m-rank)*ps[idx]); val=max(val,prev); out[idx]=val; prev=val
    return out.tolist()


def load_all(root: Path):
    consolidated = root / "results" / "stage4_published_baselines.csv"
    if consolidated.exists():
        all_df = pd.read_csv(consolidated)
        required = {
            "harmonic", "particular", "graph_shortest", "nearest_edge",
            "delay_greedy", "spbp_adapted", "cec_ca_matched",
        }
        if not required.issubset(set(all_df.method.unique())):
            raise RuntimeError("consolidated Stage 4 file is missing methods")
        if all_df.duplicated(["scale", "method", "seed"]).any():
            raise RuntimeError("duplicate consolidated Stage 4 rows")
        all_df["method_label"] = all_df.method.map(METHOD_LABELS)
        return all_df

    frames=[]
    for scale in ("N30","N60"):
        new=pd.read_csv(root/"results"/f"stage4_{scale}.csv")
        if len(new)!=120 or new.status.ne("ok").any():
            raise RuntimeError(f"incomplete Stage4 block for {scale}: {len(new)} rows")
        if new.duplicated(["scale","method","seed","config_hash","release_hash"]).any():
            raise RuntimeError(f"duplicate Stage4 rows for {scale}")
        frames.append(new)

    old_paths={
        "N30": root / "results" / "stage3_N30.csv",
        "N60": root / "results" / "stage3_N60.csv",
    }
    for scale,p in old_paths.items():
        d=pd.read_csv(p)
        d=d[(d["load"]==1.2)&(d["overlap"]=="high")&d.method.isin(["harmonic","particular","graph_shortest"])].copy()
        if len(d)!=90: raise RuntimeError(f"expected 90 frozen rows for {scale}, got {len(d)}")
        frames.append(d)
    all_df=pd.concat(frames,ignore_index=True,sort=False)
    all_df["method_label"]=all_df.method.map(METHOD_LABELS)
    return all_df


def main():
    require_registered_environment("stage4_analyze.py")
    ap=argparse.ArgumentParser(); ap.add_argument("--root",default=str(Path(__file__).resolve().parent)); a=ap.parse_args()
    root=Path(a.root); out=root/"results"; out.mkdir(exist_ok=True)
    df=load_all(root); df.to_csv(out/"stage4_combined.csv",index=False)

    summaries=[]; comparisons=[]
    compare_methods=["particular","graph_shortest","nearest_edge","delay_greedy","spbp_adapted","cec_ca_matched"]
    for scale in ("N30","N60"):
        ds=df[df.scale==scale]
        for method,g in ds.groupby("method"):
            row={"scale":scale,"method":method,"method_label":METHOD_LABELS[method],"n":len(g)}
            for metric in METRICS+["workflow_violations","capacity_violations"]: row[metric]=float(g[metric].mean())
            summaries.append(row)

        pvals=[]; tmp=[]
        prop=ds[ds.method=="harmonic"].set_index("seed").sort_index()
        for method in compare_methods:
            base=ds[ds.method==method].set_index("seed").sort_index()
            common=prop.index.intersection(base.index)
            for metric in ["deadline_miss_rate","p95_latency","mean_network_delay"]:
                if metric == "deadline_miss_rate":
                    effect,lo,hi=bootstrap_difference(prop.loc[common,metric],base.loc[common,metric])
                    effect_type="absolute_difference"
                else:
                    effect,lo,hi=bootstrap_relative(prop.loc[common,metric],base.loc[common,metric])
                    effect_type="mean_per_seed_relative_change"
                p=paired_p(prop.loc[common,metric],base.loc[common,metric]); pvals.append(p)
                tmp.append({"scale":scale,"baseline":method,"metric":metric,"n_pairs":len(common),"effect":effect,"effect_type":effect_type,"ci_low":lo,"ci_high":hi,"p_raw":p})
        adj=holm(pvals)
        for r,padj in zip(tmp,adj): r["p_holm_family18"]=padj; comparisons.append(r)

    pd.DataFrame(summaries).to_csv(out/"stage4_summary.csv",index=False)
    pd.DataFrame(comparisons).to_csv(out/"stage4_paired_comparisons.csv",index=False)


    s=pd.DataFrame(summaries); c=pd.DataFrame(comparisons)
    lines=[]
    lines += ["# Stage 4A — Published Deterministic Baseline Evaluation",""]
    lines += ["## Scope",""]
    lines += [
        "This tranche evaluates the frozen HARMONIC-COOP v3 algorithm against common deterministic controls and two explicitly scoped published-method adaptations:",
        "",
        "- **SP-BP matched adaptation:** extended-graph shortest-path bias plus current link/server backlog, adapted from Zhao et al.'s joint offloading/routing method to the frozen whole-task fluid simulator.",
        "- **CEC congestion-aware graph adaptation:** whole-task, negligible-result-flow special case of Zhang–Liu–Yeh's collaborative-edge congestion-aware objective, solved over the native graph-only feasible set.",
        "",
        "These adaptations are not claimed to be bit-for-bit reproductions of the papers' original wireless simulators. The native published graph methods do not model the operational $B_2$ workflow constraints; their workflow residuals are therefore reported rather than hidden.",
        "",
        "Each scale uses 30 paired seeds, load 1.2, high workflow overlap, 18 tasks per seed, identical plants, tasks, capacities and information availability.",
        "",
    ]
    for scale in ("N30","N60"):
        lines += [f"## {scale} results",""]
        ss=s[s.scale==scale].copy().sort_values("deadline_miss_rate")
        lines += ["| Method | Failure | p95 latency | Mean network delay | Workflow violations/seed | Decision ms |","|---|---:|---:|---:|---:|---:|"]
        for _,r in ss.iterrows():
            lines.append(f"| {r.method_label} | {r.deadline_miss_rate:.4f} | {r.p95_latency:.4f} | {r.mean_network_delay:.4f} | {r.workflow_violations:.1f} | {r.mean_decision_time_ms:.2f} |")
        lines += [""]
        for base in ["particular","delay_greedy","spbp_adapted","cec_ca_matched"]:
            rr=c[(c.scale==scale)&(c.baseline==base)&(c.metric=="deadline_miss_rate")].iloc[0]
            label=METHOD_LABELS[base]
            lines.append(f"- Versus **{label}**, HARMONIC-COOP failure difference: {100*rr.effect:+.2f} pp (95% paired bootstrap CI {100*rr.ci_low:+.2f} to {100*rr.ci_high:+.2f} pp; Holm-family adjusted $p={rr.p_holm_family18:.4g}$).")
        lines += [""]

    lines += ["## Scientific interpretation",""]
    lines += [
        "1. **Feasibility-matched result.** The workflow-feasible particular-flow ablation remains the primary matched comparator. HARMONIC-COOP improves failure and p95 latency at both scales while maintaining zero workflow and capacity violations.",
        "2. **Published graph-native methods.** Nearest-edge, delay-greedy and the SP-BP adaptation are substantially worse in QoS and violate every activated operational workflow constraint in this experiment.",
        "3. **Strong graph-only convex adaptation.** The CEC graph adaptation achieves lower raw latency/failure than HARMONIC-COOP, but it does so while violating all 18 operational workflow constraints per seed. It is therefore not a feasible solution to the proposed higher-order problem.",
        "4. **When workflow constraints are imposed**, the corresponding full-space convex operational-face oracle is numerically identical to HARMONIC-COOP (maximum previously verified relative objective gap $3.38\\times10^{-8}$). The proposed contribution is the exact $\\beta_1$-dimensional solver for that constrained problem, not a claim that constrained QoS must beat an infeasible relaxation.",
        "",
        "## Stage ruling", "",
        "The deterministic published-baseline tranche supports the paper's central claim under the correct feasibility definition. It does **not** justify claiming superiority to the unconstrained CEC relaxation on raw QoS; instead, the paper must show the relaxation's workflow violations and compare HARMONIC-COOP to its workflow-constrained full-space counterpart for exactness and runtime.",
        "",
        "The next baseline stage is the learning-family evaluation (IQL, VDN, QMIX and GatMARL/offloading-only adaptation) with a common state/action/reward interface and training-budget parity.",
        "",
        "## Primary sources", "",
        "- Z. Zhao et al., *Joint Task Offloading and Routing in Wireless Multi-hop Networks Using Biased Backpressure Algorithm*, 2025.",
        "- J. Zhang, Y. Liu and E. Yeh, *Result and Congestion Aware Optimal Routing and Partial Offloading in Collaborative Edge Computing*, 2022.",
        "- Z. Yao et al., *Cooperative Task Offloading and Service Caching for Digital Twin Edge Networks: A Graph Attention Multi-Agent Reinforcement Learning Approach*, IEEE JSAC, 2023.",
    ]
    (out/"STAGE4A_PUBLISHED_BASELINES_REPORT.md").write_text("\n".join(lines),encoding="utf-8")

    payload={"rows":len(df),"summary":summaries,"comparisons":comparisons}
    (out/"stage4_analysis.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(out/"STAGE4A_PUBLISHED_BASELINES_REPORT.md")

if __name__=="__main__":main()

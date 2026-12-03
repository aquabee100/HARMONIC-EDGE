import numpy as np
import pandas as pd
from r8_common import OUTPUT_DIR
from r8_topologies import describe
from r8_topology_generalization import FAMILIES

import sys
files = sys.argv[1:] or ["r8_topology_rows.csv"]
d = pd.concat([pd.read_csv(OUTPUT_DIR / f) for f in files], ignore_index=True)
d.to_csv(OUTPUT_DIR / "r8_topology_rows_all.csv", index=False)

from r8_topology_generalization import family_members
SEEDS = sorted(set(d.loc[~d.topology.str.startswith("GeNESIS"), "seed"].astype(int)))
desc = []
for fam in FAMILIES:
    for seed, topo in family_members(fam, SEEDS):
        x = describe(topo); x.update(name=fam, seed=seed); desc.append(x)
desc = pd.DataFrame(desc); desc.to_csv(OUTPUT_DIR / "r8_topology_descriptions.csv", index=False)

out = []
for fam in FAMILIES:
    g = d[d.topology == fam]
    if g.empty:
        continue
    c = g[g.variant == "Certified"].set_index(["seed", "regime"])
    gen = g[g.variant == "Generic B&B"].set_index(["seed", "regime"])
    fr = g[g.variant == "Certified, full edge-space routing"].set_index(["seed", "regime"])
    fa = g[g.variant == "Fast"].set_index(["seed", "regime"])
    if "harmonic_routing_time_s" in fr and fr["harmonic_routing_time_s"].notna().any():
        ratio = (fr.routing_time_s / fr.routing_calls) / (fr.harmonic_routing_time_s / fr.harmonic_routing_calls)
    else:
        ratio = (fr.routing_time_s / fr.routing_calls) / (c.routing_time_s / c.routing_calls)
    reg = g[g.variant.str.endswith("[registered]")]
    nat = g[g.variant.str.endswith("[native]")]
    feas = reg[np.isfinite(reg.objective)]
    wins = (feas.rel_gap_vs_certified_pct > 1e-3).sum(); ties = (feas.rel_gap_vs_certified_pct.abs() <= 1e-3).sum()
    losses = (feas.rel_gap_vs_certified_pct < -1e-3).sum()
    dd = desc[desc.name == fam]
    out.append({
        "family": fam, "instances": len(c),
        "nodes": f"{dd.n_nodes.min()}-{dd.n_nodes.max()}", "links": f"{dd.n_edges.min()}-{dd.n_edges.max()}",
        "beta_1": f"{dd.beta_1.min()}-{dd.beta_1.max()}", "planar": int(dd.planar.sum()),
        "basis_ms_med": 1e3 * c.basis_s.median(),
        "route_speedup_med": float(np.median(ratio)),
        "cert_closed": int(c.certified_optimal.sum()), "cert_evals_med": c.complete_evaluations.median(),
        "cert_time_med": c.wall_time_s.median(),
        "generic_closed": int(gen.certified_optimal.sum()), "generic_evals_med": gen.complete_evaluations.median(),
        "generic_time_med": gen.wall_time_s.median(),
        "fast_opt": int((fa.rel_gap_vs_certified_pct.abs() < 1e-3).sum()), "fast_gap_max": fa.rel_gap_vs_certified_pct.max(),
        "baseline_wins": int(wins), "baseline_ties": int(ties), "baseline_losses": int(losses),
        "baseline_gap_mean": reg.rel_gap_vs_certified_pct[np.isfinite(reg.rel_gap_vs_certified_pct)].mean(),
        "baseline_infeasible": int((~np.isfinite(reg.objective)).sum()),
        "native_wf_viol": int((nat.workflow_violation > 2e-6).sum()), "native_n": len(nat),
        "native_wf_viol_max": nat.workflow_violation.max(),
    })
s = pd.DataFrame(out)
s.to_csv(OUTPUT_DIR / "r8_topology_summary.csv", index=False)
pd.set_option("display.width", 250)
print(s.T.to_string())
reg = d[d.variant.str.endswith("[registered]")]
print(reg.groupby("variant").rel_gap_vs_certified_pct.agg(["mean", "min", "max", "count"]))

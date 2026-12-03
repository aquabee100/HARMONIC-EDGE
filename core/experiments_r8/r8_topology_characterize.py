from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from r8_common import OUTPUT_DIR
from r8_topologies import build_complex
from r8_topology_generalization import FAMILIES, family_members
from harmonic_coop.hodge import harmonic_basis


def main():
    rows = []
    for fam in FAMILIES:
        for seed, topo in family_members(fam, range(1, 7)):
            cx = build_complex(topo)
            G = nx.Graph(); G.add_nodes_from(range(cx.n_nodes)); G.add_edges_from(cx.edges)
            br = list(nx.bridges(G))
            B2 = np.asarray(cx.B2, float)
            sig = nx.weisfeiler_lehman_graph_hash(G, iterations=4)
            rows.append(dict(family=fam, seed=seed, nodes=cx.n_nodes, links=cx.n_edges,
                             registered=int(np.linalg.matrix_rank(B2)) if B2.size else 0,
                             cycle_rank=cx.n_edges - cx.n_nodes + nx.number_connected_components(G),
                             beta_1=harmonic_basis(cx).beta_1, bridges=len(br),
                             bridge_share=len(br) / cx.n_edges, servers=len(topo.servers), structure=sig))
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "r8_topology_characterization_rows.csv", index=False)
    def rng(x):
        lo, hi = int(x.min()), int(x.max())
        return str(lo) if lo == hi else f"{lo}-{hi}"
    s = df.groupby("family", sort=False).agg(
        members=("seed", "size"), distinct_structures=("structure", "nunique"),
        nodes=("nodes", rng), links=("links", rng), registered=("registered", rng),
        cycle_rank=("cycle_rank", rng), beta_1=("beta_1", rng), bridges=("bridges", rng),
        bridge_share_pct=("bridge_share", lambda x: f"{100*x.min():.0f}-{100*x.max():.0f}")).reset_index()
    s.to_csv(OUTPUT_DIR / "r8_topology_characterization.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()

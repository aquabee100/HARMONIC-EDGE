from __future__ import annotations

import argparse
import itertools
import time
import zlib

import pandas as pd

from r8_common import OUTPUT_DIR, r6_engine
from r8_certificate_audit import grid_cases, topo_cases
from r8_topology_generalization import FAMILIES, family_members
from r8_topologies import build_complex, build_instance_from_topology
from r8_common import AuditSpec, build_instance
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.dynamic_offloading import InfeasibleBatchError, UnresolvedBatchError


def cases():
    seeds = [8110, 8111, 8112, 8113, 8114, 8115]
    regimes = ("tight", "very_tight_loaded")
    inf = pd.read_csv(OUTPUT_DIR / "r8_topology_rows_merged.csv")
    inf = inf[inf.variant == "instance infeasible"][["topology", "seed", "regime"]]
    return itertools.chain(
        grid_cases([3, 4, 5], seeds, regimes, [8110, 8111]),
        topo_cases(["GENIND-S", "Ring-of-rings", "Mesh-40", "GeNESIS-SWaT", "GeNESIS-EPIC"],
                   3, regimes, 4, [tuple(r) for r in inf.itertuples(index=False)]))


def campaign_cases():
    for K in (4, 5):
        for seed in range(8110, 8122):
            plant, tasks, kw, ls, ss = build_instance(AuditSpec(K=K, n_servers=4), seed, "tight")
            yield dict(source="ablation", family="S16 grid", seed=seed, regime="tight", K=K), \
                (plant, kw, ls, ss, tasks)
    for fam in FAMILIES:
        for seed, topo in family_members(fam, range(1, 7)):
            cx = build_complex(topo); Hs = harmonic_basis(cx)
            for regime in ("tight", "very_tight_loaded"):
                plant, tasks, kw, ls, ss = build_instance_from_topology(topo, seed, regime, 4, cx=cx, Hs=Hs)
                yield dict(source="topology", family=fam, seed=seed, regime=regime, K=4), \
                    (plant, kw, ls, ss, tasks)


def run(meta, plant, kw, ls, ss, tasks):
    row = dict(meta)
    tasks = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    for flag in (False, True):
        eng = r6_engine(plant, kw, ls, ss)
        eng.certified_solver_fallback = flag
        tag = "new" if flag else "old"
        t0 = time.perf_counter()
        try:
            b = eng.decide_batch(list(tasks))
            order = {d.task_id: d.server for d in b.decisions}
            row[f"{tag}_placement"] = str(tuple(int(order[t.task_id]) for t in tasks))
            row[f"{tag}_claim"] = "optimal" if b.certified_optimal else "not closed"
            row[f"{tag}_upper"] = float(b.certified_upper_bound)
        except UnresolvedBatchError:
            row[f"{tag}_claim"] = "unresolved"
        except InfeasibleBatchError:
            row[f"{tag}_claim"] = "infeasible"
        row[f"{tag}_s"] = time.perf_counter() - t0
        if flag:
            log = eng._fallback_log
            row["fallback_calls"] = len(log)
            for s in ("optimal", "infeasible", "unresolved"):
                row[f"fallback_{s}"] = log.count(s)
    row["same_decision"] = int(row.get("old_claim") == row.get("new_claim")
                               and row.get("old_placement") == row.get("new_placement"))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--set", choices=["audit", "campaign"], default="audit")
    a = ap.parse_args()
    rows = []
    gen = cases() if a.set == "audit" else campaign_cases()
    for meta, (plant, kw, ls, ss, tasks) in gen:
        key = f"{meta['source']}|{meta['family']}|{meta['seed']}|{meta['regime']}|{meta['K']}"
        if zlib.crc32(key.encode()) % a.parts != a.part:
            continue
        r = run(meta, plant, kw, ls, ss, tasks)
        rows.append(r)
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"r8_fallback_check_{a.set}_part{a.part}.csv", index=False)
        print({k: r.get(k) for k in ("family", "seed", "regime", "K", "old_claim", "new_claim",
                                    "same_decision", "fallback_calls", "old_s", "new_s")}, flush=True)


if __name__ == "__main__":
    main()

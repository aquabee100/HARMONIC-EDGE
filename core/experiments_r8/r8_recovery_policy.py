from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.linalg import null_space

import r8_robustness as rb
import r8_recovery_tiers as RT
from r8_common import OUTPUT_DIR, r6_engine
from harmonic_coop.dynamic_offloading import InfeasibleBatchError


def relation_status(B2, F):
    nf = B2.shape[1]
    st = np.array(["intact"] * nf, dtype=object)
    if not F or nf == 0:
        return st
    touched = [f for f in range(nf) if np.any(np.abs(B2[F, f]) > 0)]
    if not touched:
        return st
    N = null_space(B2[np.ix_(F, touched)])
    for j, f in enumerate(touched):
        st[f] = "merged" if (N.size and np.max(np.abs(N[j, :])) > 1e-9) else "dropped"
    return st


def tags_for(B2, tasks):
    nf = B2.shape[1]
    owned = {t.workflow_id for t in tasks if t.workflow_id < nf}
    tag = np.array(["best effort"] * nf, dtype=object)
    support = [set(np.nonzero(np.abs(B2[:, f]) > 0)[0]) for f in range(nf)]
    for f in range(nf):
        if f in owned:
            tag[f] = "hard"
        elif any(support[f] & support[h] for h in owned):
            tag[f] = "degradable"
    return tag, support, owned


def forbidden(tag, status):
    return (tag == "hard" and status != "intact") or (tag == "degradable" and status == "dropped")


def recover(plant, tasks, kw, ls, ss, fe, fn, placement):
    if not tasks:
        return True, 0.0, "nothing to route"
    m = RT.tier_model(plant, tasks, kw, ls, ss, fe, fn, "implied")
    t0 = time.perf_counter()
    if fn is None or fn not in placement:
        ok, obj, ms, res = RT.reroute_tier(m, placement)
        if ok:
            return True, time.perf_counter() - t0, "re-route"
    ok, obj, s, res, closed = RT.redecide_tier(m)
    return ok, time.perf_counter() - t0, "re-decision" if ok else "-"


def run(rng_seed=7):
    rows = []
    rng = np.random.default_rng(rng_seed)
    for name, seed, plant, tasks, kw, ls, ss in rb.instances():
        eng = r6_engine(plant, kw, ls, ss)
        try:
            base = eng.decide_batch(tasks)
        except InfeasibleBatchError:
            continue
        order = {d.task_id: d for d in base.decisions}
        ordered = sorted(tasks, key=lambda t: (t.arrival, t.task_id))
        placement = tuple(order[t.task_id].server for t in ordered)
        X = np.vstack([order[t.task_id].commodity_flow for t in ordered])
        cx = plant.cx
        B2 = np.asarray(cx.B2, float)
        tag, support, owned = tags_for(B2, tasks)
        for kind, fe, fn in RT.events(plant, tasks, placement, X, rng):
            failed = set(fe)
            if fn is not None:
                failed |= {k for k, (i, j) in enumerate(cx.edges) if fn in (i, j)}
            st = relation_status(B2, sorted(failed))
            bad = [f for f in range(cx.n_faces) if forbidden(tag[f], st[f])]
            protects = {}
            for f in range(cx.n_faces):
                if tag[f] == "hard":
                    protects[f] = {f}
                elif tag[f] == "degradable":
                    protects[f] = {h for h in owned if support[f] & support[h]}
            base_row = dict(instance=name, seed=seed, scenario=kind, failed_node=fn, K=len(tasks),
                            relations=cx.n_faces, hard=int((tag == "hard").sum()),
                            degradable=int((tag == "degradable").sum()),
                            merged=int((st == "merged").sum()), dropped=int((st == "dropped").sum()),
                            forbidden_relations=len(bad))
            for policy in ("unrestricted", "strict-only", "policy-aware"):
                if policy == "unrestricted":
                    deferred = set()
                elif policy == "strict-only":
                    deferred = {t.task_id for t in tasks} if (st != "intact").any() else set()
                else:
                    rings = set().union(*[protects[f] for f in bad]) if bad else set()
                    deferred = {t.task_id for t in tasks if t.workflow_id in rings}
                keep = [t for t in ordered if t.task_id not in deferred]
                pl = tuple(order[t.task_id].server for t in keep)
                ok, sec, by = recover(plant, keep, kw, ls, ss, fe, fn, pl)
                served_rings = {t.workflow_id for t in keep} if ok else set()
                unauth = sum(1 for f in bad if protects[f] & served_rings)
                rows.append(dict(base_row, policy=policy, plan_installed=int(ok), recovered_by=by,
                                 tasks_deferred=len(deferred), tasks_served=len(keep) if ok else 0,
                                 tasks_unserved=0 if ok else len(keep), unauthorised_relaxations=unauth,
                                 recovery_s=sec))
            print(name, seed, kind, fe, fn, f"bad={len(bad)}",
                  {r["policy"]: (r["plan_installed"], r["tasks_deferred"], r["unauthorised_relaxations"])
                   for r in rows[-3:]}, flush=True)
    return pd.DataFrame(rows)


def main():
    rb.GRID_SEEDS, rb.GENIND_SEEDS, rb.USE_GENESIS = (8110, 8111, 8112, 8113, 8114, 8115), (1, 2, 3, 4, 5, 6), True
    df = run()
    df.to_csv(OUTPUT_DIR / "r8_recovery_policy_rows.csv", index=False)
    g = df.groupby("policy", sort=False).agg(events=("instance", "size"), plan_installed=("plan_installed", "sum"),
                                              tasks_served=("tasks_served", "sum"),
                                              tasks_deferred=("tasks_deferred", "sum"),
                                              tasks_unserved=("tasks_unserved", "sum"),
                                              unauthorised=("unauthorised_relaxations", "sum"),
                                              events_unauthorised=("unauthorised_relaxations", lambda x: int((x > 0).sum())),
                                              recovery_ms_median=("recovery_s", lambda x: 1e3 * x.median()))
    print(g.to_string())


if __name__ == "__main__":
    main()

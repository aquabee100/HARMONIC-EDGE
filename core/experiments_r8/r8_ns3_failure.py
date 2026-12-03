from __future__ import annotations

import argparse
import csv
import subprocess
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from r8_common import (OUTPUT_DIR, AuditSpec, build_instance, exact_evaluate,
                       r6_engine)
from r8_robustness import degrade
from r8_topologies import GENESIS_STOCK as GENESIS_PLANTS, build_instance_from_topology, genesis
from harmonic_coop.dynamic_offloading import InfeasibleBatchError

BYTES_PER_VOLUME = 1_000_000.0
T_DETECT = 0.020
CASES = OUTPUT_DIR / "ns3_failure_cases"


def instances():
    for regime in ("nominal", "tight", "very_tight_loaded"):
        for seed in range(900, 910):
            plant, tasks, kw, ls, ss = build_instance(AuditSpec(), seed, regime)
            yield f"S16_{regime}_{seed}", seed, plant, tasks, kw, ls, ss
    for name in GENESIS_PLANTS:
        seed = int(name.split("_")[1].split("-")[0])
        plant, tasks, kw, ls, ss = build_instance_from_topology(genesis(name), seed, "tight", 3)
        yield f"GeNESIS-{name.split('_')[0]}_{seed}", seed, plant, tasks, kw, ls, ss


def flows_of(batch, tasks):
    order = {d.task_id: d for d in batch.decisions}
    return [order[t.task_id] for t in sorted(tasks, key=lambda t: (t.arrival, t.task_id))]


def write_case(case_dir, plant, ls, decision_time, rows, failures):
    case_dir.mkdir(parents=True, exist_ok=True)
    with open(case_dir / "edges.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["edge_id", "u", "v", "capacity_model_volume_per_s", "capacity_payload_Bps", "backlog_s"])
        for e, (u, v) in enumerate(plant.cx.edges):
            c = float(plant.link_capacity[e])
            w.writerow([e, u, v, repr(c), repr(c * BYTES_PER_VOLUME), repr(max(float(ls[e]) - decision_time, 0.0))])
    with open(case_dir / "flows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["edge_id", "task_index", "phase", "payload_bytes", "dst_port", "start_s", "stop_s"])
        for r in rows:
            w.writerow([r["edge"], r["task"], r["phase"], r["bytes"], 0, repr(r["start"]), repr(r["stop"])])
    with open(case_dir / "failures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["edge_id", "fail_s"])
        for e, t in failures:
            w.writerow([e, repr(t)])


def flow_rows(X_rows, tasks_idx, phase, start, stop, edge_map=None):
    rows = []
    for k in tasks_idx:
        if X_rows[k] is None:
            continue
        x = np.asarray(X_rows[k], float)
        for j, xe in enumerate(x):
            a = abs(float(xe))
            if a <= 1e-14:
                continue
            e = j if edge_map is None else edge_map[j]
            rows.append({"edge": e, "task": k, "phase": phase, "bytes": max(1, int(round(a * BYTES_PER_VOLUME))),
                         "start": start, "stop": stop, "weight": a})
    return rows


def run_ns3(binary, case_dir):
    out = case_dir / "results.csv"
    subprocess.run([str(binary), f"--caseDir={case_dir}", f"--output={out}"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800)
    return pd.read_csv(out)


def score(rows, res, tasks_info, servers_avail, server_of, needed):
    df = pd.DataFrame(rows).merge(res, left_on=["edge", "task", "phase"],
                                  right_on=["edge_id", "task_index", "phase"], how="left")
    out, avail = [], dict(servers_avail)
    for k, info in enumerate(tasks_info):
        g = df[df.apply(lambda r: (int(r.task), int(r.edge), int(r.phase)) in needed[k], axis=1)] if len(df) else df
        delivered = len(g) > 0 and bool((g.rx_payload_bytes >= g.bytes).all())
        net = float(g.last_rx_s.max()) if delivered else np.inf
        s = server_of[k]
        if delivered:
            nf = max(info["arrival"], 0.0) + net
            st = max(nf, avail.get(s, 0.0), info["arrival"])
            comp = st + info["compute"][s]
            avail[s] = comp
        else:
            comp = np.inf
        out.append({"task": k, "delivered": int(delivered), "net_delay": net, "completion": comp,
                    "deadline_met": int(comp <= info["deadline"] + 1e-12)})
    return out


def needed_of(rows, tasks, exclude_edge=None, phases=(0, 1), drop=()):
    need = {k: set() for k in tasks}
    for r in rows:
        if r["phase"] in phases and r["edge"] != exclude_edge and (r["task"], r["phase"]) not in drop:
            need[r["task"]].add((r["task"], r["edge"], r["phase"]))
    return need


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True, help="failure-replay executable")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", choices=["connectivity", "implied"], default="connectivity",
                    help="relation handling after the failure")
    ap.add_argument("--out", default="r8_ns3_failure_rows.csv")
    args = ap.parse_args()
    global CASES
    if args.model == "implied":
        CASES = OUTPUT_DIR / "ns3_failure_cases_implied"
    import r8_recovery_tiers as RT
    binary = Path(args.binary).resolve()
    rng = np.random.default_rng(2026)
    summary = []
    for n_inst, (name, seed, plant, tasks, kw, ls, ss) in enumerate(instances()):
        if args.limit and n_inst >= args.limit:
            break
        ordered = sorted(tasks, key=lambda t: (t.arrival, t.task_id))
        t0 = max(t.arrival for t in ordered)
        try:
            base = r6_engine(plant, kw, ls, ss).decide_batch(tasks)
        except InfeasibleBatchError as exc:
            print(name, "SKIP: intact batch certified infeasible:", exc, flush=True)
            summary.append({"instance": name, "family": name.split("_")[0], "policy": "instance infeasible"})
            continue
        decs = flows_of(base, tasks)
        X = [d.commodity_flow for d in decs]
        placement = tuple(d.server for d in decs)
        info = [{"volume": float(d.data_volume), "arrival": float(d.arrival) - t0, "deadline": float(d.deadline) - t0,
                 "compute": {s: float(d.compute_load) / max(float(plant.server_speed[s]), 1e-15) for s in plant.servers}}
                for d in decs]
        avail0 = {s: max(float(ss[s]) - t0, 0.0) for s in plant.servers}

        G = nx.Graph(); G.add_edges_from(plant.cx.edges)
        bridges = {frozenset(e) for e in nx.bridges(G)}
        load = np.abs(np.vstack(X)).sum(axis=0)
        cand = [j for j, e in enumerate(plant.cx.edges) if frozenset(e) not in bridges and load[j] > 1e-7]
        if not cand:
            summary.append({"instance": name, "family": name.split("_")[0], "policy": "no candidate edge"})
            continue
        worst = int(max(cand, key=lambda j: load[j]))
        other = [j for j in cand if j != worst]
        picks = [("max-load", worst)] + ([("random", int(rng.choice(other)))] if other else [])

        rows = flow_rows(X, range(3), 0, 0.0, 1e9)
        cdir = CASES / name / "none"
        write_case(cdir, plant, ls, t0, rows, [])
        res_ref = run_ns3(binary, cdir)
        ref = score(rows, res_ref, info, avail0, placement, needed_of(rows, range(3)))

        for kind, fe in picks:
            t_f = 0.5 * float(res_ref.loc[res_ref.edge_id == fe, "last_rx_s"].max())
            if args.model == "implied":
                m = RT.tier_model(plant, tasks, kw, ls, ss, (fe,), None, "implied")
                plant2, tasks2, kw2, ls2, ss2, basis_s, keep = (m["plant"], m["tasks"], m["kw"], m["ls"], m["ss"],
                                                                m["basis_s"], m["keep"])
                mk = lambda: RT.make_engine(m)
            else:
                plant2, tasks2, kw2, ls2, ss2, basis_s, keep, _ = degrade(plant, tasks, kw, ls, ss, (fe,), None)
                mk = lambda: r6_engine(plant2, kw2, ls2, ss2)
            category = RT.classify(np.asarray(plant.cx.B2, float), [fe])["event_category"]
            rows_s = flow_rows(X, range(3), 0, 0.0, 1e9)
            cdir = CASES / name / f"{kind}_static"
            write_case(cdir, plant, ls, t0, rows_s, [(fe, t_f)])
            res_s = run_ns3(binary, cdir)
            lost = {}
            for k in range(3):
                r = res_s[(res_s.edge_id == fe) & (res_s.task_index == k)]
                lost[k] = int((r.payload_bytes - r.rx_payload_bytes).sum()) if len(r) else 0
            affected = [k for k in range(3) if lost[k] > 0]
            results = {"none": ref,
                       "static": score(rows_s, res_s, info, avail0, placement, needed_of(rows_s, range(3)))}
            t1 = time.perf_counter()
            eng = mk()
            o2 = sorted(tasks2, key=lambda t: (t.arrival, t.task_id))
            ev = exact_evaluate(eng, tuple(o2), placement, max(t.arrival for t in o2))
            t_rr = time.perf_counter() - t1 + basis_s
            t1 = time.perf_counter()
            try:
                b2 = mk().decide_batch(tasks2)
                d2 = flows_of(b2, tasks2)
                X_rd, pl_rd, rd_ok = [d.commodity_flow for d in d2], tuple(d.server for d in d2), True
            except InfeasibleBatchError:
                rd_ok, X_rd, pl_rd = False, None, None
            t_rd = time.perf_counter() - t1 + basis_s
            for pol, ok, Xn, pl, trec in (("reroute", bool(ev.feasible), getattr(ev.routing, "X", None), placement, t_rr),
                                          ("redecide", rd_ok, X_rd, pl_rd, t_rd)):
                if not ok or not affected:
                    results[pol] = None if not ok else results["static"]
                    continue
                t_r = t_f + T_DETECT + trec
                rows = flow_rows(X, [k for k in range(3) if k not in affected], 0, 0.0, 1e9)
                drop, moved = set(), []
                for k in affected:
                    vol_bytes = info[k]["volume"] * BYTES_PER_VOLUME
                    if pl[k] == placement[k]:
                        rows += flow_rows(X, [k], 0, 0.0, 1e9)
                        frac = lost[k] / vol_bytes
                        rows += flow_rows([np.asarray(Xn[k]) * frac if j == k else None for j in range(3)],
                                          [k], 1, t_r, 1e9, edge_map=keep)
                    else:
                        moved.append(k)
                        rows += flow_rows(X, [k], 0, 0.0, t_r)
                        rows += flow_rows(Xn, [k], 1, t_r, 1e9, edge_map=keep)
                        drop.add((k, 0))
                srv = [pl[k] if k in affected else placement[k] for k in range(3)]
                cdir = CASES / name / f"{kind}_{pol}"
                write_case(cdir, plant, ls, t0, rows, [(fe, t_f)])
                need = needed_of(rows, range(3), exclude_edge=fe, drop=drop)
                for k in range(3):
                    if k not in affected:
                        need[k] |= {(k, fe, 0)} if any(r["edge"] == fe and r["task"] == k for r in rows) else set()
                results[pol] = score(rows, run_ns3(binary, cdir), info, avail0, srv, need)
                results[pol + "_moved"] = moved
            for pol in ("none", "static", "reroute", "redecide"):
                sc = results.get(pol)
                if sc is None:
                    summary.append({"instance": name, "family": name.split("_")[0], "failure": kind, "policy": pol,
                                    "event_category": category, "model": args.model, "feasible": 0, "affected": len(affected)})
                    continue
                aff = [x for x in sc if x["task"] in affected]
                summary.append({
                    "instance": name, "family": name.split("_")[0], "failure": kind, "edge": fe, "policy": pol,
                    "event_category": category, "model": args.model, "feasible": 1, "affected": len(affected), "lost_bytes": sum(lost.values()), "t_f": t_f,
                    "t_recover": {"reroute": t_rr, "redecide": t_rd}.get(pol, np.nan),
                    "moved": len(results.get(pol + "_moved", [])),
                    "delivered": sum(x["delivered"] for x in sc), "deadline_met": sum(x["deadline_met"] for x in sc),
                    "aff_delivered": sum(x["delivered"] for x in aff),
                    "aff_deadline_met": sum(x["deadline_met"] for x in aff),
                    "aff_completion_mean": float(np.mean([x["completion"] for x in aff])) if aff else np.nan,
                    "ref_aff_completion_mean": float(np.mean([ref[x["task"]]["completion"] for x in aff])) if aff else np.nan,
                    "ref_deadline_met": sum(x["deadline_met"] for x in ref),
                })
            print(name, kind, fe, "affected", affected, "lost", sum(lost.values()),
                  {p: (sum(x["delivered"] for x in v), sum(x["deadline_met"] for x in v)) if isinstance(v, list) and v and isinstance(v[0], dict) else v
                   for p, v in results.items() if not p.endswith("_moved")},
                  f"t_rr={1e3*t_rr:.1f}ms t_rd={1e3*t_rd:.0f}ms", flush=True)
            pd.DataFrame(summary).to_csv(OUTPUT_DIR / args.out, index=False)
    df = pd.DataFrame(summary)
    df.to_csv(OUTPUT_DIR / args.out, index=False)
    s = df.groupby(["family", "policy"]).agg(
        events=("instance", "size"), feasible=("feasible", "sum"), affected=("affected", "sum"),
        aff_delivered=("aff_delivered", "sum"), aff_deadline=("aff_deadline_met", "sum"),
        all_delivered=("delivered", "sum"), all_deadline=("deadline_met", "sum"),
        t_recover_med_ms=("t_recover", lambda x: 1e3 * np.nanmedian(x) if np.isfinite(x).any() else np.nan)).reset_index()
    s.to_csv(OUTPUT_DIR / args.out.replace("_rows", "_summary"), index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()

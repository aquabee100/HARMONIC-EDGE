"""Run Stage 4A matched deterministic published baselines."""
from __future__ import annotations

import argparse, csv, traceback
from pathlib import Path
from time import perf_counter
import numpy as np

from harmonic_coop import PublishedBaselineEngine, summarise_dynamic_run
from stage3_configs import build_stage3_plant, generate_stage3_tasks
from stage4_configs import (
    SCALES, LOAD, OVERLAP, SEEDS, METHODS,
    baseline_engine_kwargs, config_hash, release_hash,
)
from harmonic_coop.registered_environment import require_registered_environment

FIELDS = [
    "scale","n_nodes","n_edges","n_faces","beta_1","load","overlap","method","seed",
    "n_tasks","n_batches","deadline_miss_rate","mean_latency","p95_latency","p99_latency",
    "mean_network_delay","p95_network_delay","mean_compute_wait","total_objective",
    "total_routing_objective","max_link_utilisation","mean_decision_time_ms","runtime_s",
    "capacity_violations","workflow_violations","max_capacity_violation","max_equality_violation",
    "max_workflow_violation","config_hash","release_hash","status","error",
]


def existing_keys(path: Path) -> set[tuple]:
    if not path.exists(): return set()
    with path.open(newline="", encoding="utf-8") as f: rows=list(csv.DictReader(f))
    keys=[(r["scale"],r["method"],r["seed"],r["config_hash"],r["release_hash"]) for r in rows]
    if len(keys)!=len(set(keys)): raise RuntimeError(f"duplicate rows in {path}")
    return set(keys)


def run_one(scale: str, method: str, seed: int, cfg: str, rel: str) -> dict:
    plant, hotspots = build_stage3_plant(scale, seed)
    tasks = generate_stage3_tasks(plant, hotspots, scale, LOAD, OVERLAP, seed)
    eng = PublishedBaselineEngine(
        plant,
        solver_mode="graph_shortest",
        published_mode=method,
        rng_seed=seed,
        **baseline_engine_kwargs(),
    )
    t0=perf_counter(); batches=eng.run(tasks); runtime=perf_counter()-t0
    met=summarise_dynamic_run(batches, plant)
    dec=[d for b in batches for d in b.decisions]
    return {
        "scale":scale,"n_nodes":plant.n_nodes,"n_edges":plant.cx.n_edges,"n_faces":plant.cx.n_faces,
        "beta_1":met.beta_1,"load":LOAD,"overlap":OVERLAP,"method":method,"seed":seed,
        "n_tasks":met.n_tasks,"n_batches":met.n_batches,"deadline_miss_rate":met.deadline_miss_rate,
        "mean_latency":met.mean_latency,"p95_latency":met.p95_latency,"p99_latency":met.p99_latency,
        "mean_network_delay":met.mean_network_delay,"p95_network_delay":met.p95_network_delay,
        "mean_compute_wait":met.mean_compute_wait,"total_objective":float(sum(b.objective for b in batches)),
        "total_routing_objective":met.total_routing_objective,"max_link_utilisation":met.max_link_utilisation,
        "mean_decision_time_ms":met.mean_decision_time_ms,"runtime_s":runtime,
        "capacity_violations":met.capacity_violations,"workflow_violations":met.workflow_violations,
        "max_capacity_violation":float(max((b.capacity_violation for b in batches),default=0.0)),
        "max_equality_violation":float(max((b.equality_violation for b in batches),default=0.0)),
        "max_workflow_violation":float(max((d.workflow_violation for d in dec),default=0.0)),
        "config_hash":cfg,"release_hash":rel,"status":"ok","error":"",
    }


def main():
    require_registered_environment("stage4_run.py")
    ap=argparse.ArgumentParser(); ap.add_argument("--output-dir",default="results")
    ap.add_argument("--scales",nargs="+",choices=SCALES,default=list(SCALES))
    ap.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS)); ap.add_argument("--fail-fast",action="store_true")
    a=ap.parse_args(); outdir=Path(a.output_dir); outdir.mkdir(parents=True,exist_ok=True)
    cfg=config_hash(); rel=release_hash()
    for scale in a.scales:
        path=outdir/f"stage4_{scale}.csv"; existing=existing_keys(path)
        for seed in a.seeds:
            rows=[]
            for method in a.methods:
                key=(scale,method,str(seed),cfg,rel)
                if key in existing: continue
                try: row=run_one(scale,method,seed,cfg,rel)
                except Exception as exc:
                    if a.fail_fast: raise
                    traceback.print_exc()
                    row={k:"" for k in FIELDS}; row.update({"scale":scale,"method":method,"seed":seed,"config_hash":cfg,"release_hash":rel,"status":"error","error":f"{type(exc).__name__}: {exc}"})
                rows.append(row)
            if rows:
                header=not path.exists()
                with path.open("a",newline="",encoding="utf-8") as f:
                    w=csv.DictWriter(f,fieldnames=FIELDS)
                    if header:w.writeheader()
                    w.writerows(rows)
                print(scale,seed,sum(r["status"]=="ok" for r in rows),"/",len(rows),flush=True)

if __name__=="__main__":main()

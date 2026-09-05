from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import pandas as pd

from harmonic_coop import (
    DynamicHarmonicOffloadingEngine,
    PUBLISHED_METHODS_R4A8,
    WorkflowConstrainedPublishedEngineR4A8,
    harmonic_basis,
)
from harmonic_coop.final_policy import (
    FINAL_SOLVER_TOL,
    R5A8_TAIL_LATENCY_WEIGHT,
    r6_certified_policy_kwargs,
)
from r6_m5_common import result_record
from stage3_configs import build_stage3_plant, engine_kwargs, generate_stage3_tasks
from harmonic_coop.registered_environment import require_registered_environment

ADJUST = {"data_msga_sahni2019": 2, "mhmt_pco_sahni2021": 2}
METHODS = ("harmonic_coop",) + tuple(PUBLISHED_METHODS_R4A8)


def run_one(scale: str, seed: int, method: str) -> dict:
    plant, hot = build_stage3_plant(scale, seed)
    tasks = generate_stage3_tasks(plant, hot, scale, 1.2, "high", seed)
    H = harmonic_basis(plant.cx)
    kw = dict(engine_kwargs())
    if method == "harmonic_coop":
        kw.update(r6_certified_policy_kwargs("harmonic", timeline_mode="execution_only", time_budget_s=0.1))
        eng = DynamicHarmonicOffloadingEngine(
            plant, solver_mode="harmonic", rng_seed=seed,
            precomputed_harmonic=H, **kw
        )
    else:
        kw.update({
            "timeline_mode": "execution_only",
            "split_infeasible_batches": True,
            "invariant_edge_tol": 1e-10,
            "final_solver_tol": FINAL_SOLVER_TOL,
            "tail_latency_weight": R5A8_TAIL_LATENCY_WEIGHT,
        })
        eng = WorkflowConstrainedPublishedEngineR4A8(
            plant, published_mode=method, solver_mode="harmonic",
            rng_seed=seed, precomputed_harmonic=H,
            adaptation_coordinate_passes=ADJUST.get(method, 0), **kw
        )
    t0 = perf_counter()
    batches = eng.run(tasks)
    return result_record(
        campaign="r6_m5a_primary_baselines", scale=scale, seed=seed,
        method=method, plant=plant, batches=batches,
        runtime_s=perf_counter() - t0,
        extra={"adaptation_coordinate_passes": ADJUST.get(method, 0), "comparison_timeline": "execution_only_with_measured_wall_decomposition"},
    )


def main() -> None:
    require_registered_environment("r6_m5_primary_baselines.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(6000, 6010)))
    ap.add_argument("--scales", nargs="+", default=["N30", "N60"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    args = ap.parse_args()
    selected_methods = tuple(args.methods)
    unknown = set(selected_methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    done = set()
    if not old.empty:
        done = set(zip(old["scale"], old["seed"].astype(int), old["method"]))
    jobs = [(s, seed, m) for s in args.scales for seed in args.seeds for m in selected_methods if (s, seed, m) not in done]
    rows = old.to_dict("records") if not old.empty else []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, *job): job for job in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            rows.append(row)
            pd.DataFrame(rows).sort_values(["scale", "seed", "method"]).to_csv(out, index=False)
            print(f"[{i}/{len(jobs)}] {row['scale']} {row['seed']} {row['method']} score={row['total_base_realised_objective']:.4f}", flush=True)
    pd.DataFrame(rows).sort_values(["scale", "seed", "method"]).to_csv(out, index=False)


if __name__ == "__main__":
    main()

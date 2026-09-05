from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import pandas as pd

from harmonic_coop import (
    DynamicHarmonicOffloadingEngine,
    WorkflowConstrainedPublishedEngineR4A8,
    harmonic_basis,
)
from harmonic_coop.final_policy import FINAL_SOLVER_TOL, r6_certified_policy_kwargs
from r6_m5_common import result_record
from stage3_configs import build_stage3_plant, engine_kwargs, generate_stage3_tasks

def _require_registered_environment(context):
    """Registered execution environment for reproducible certified campaigns.

    Vendored so experiment drivers outside `source/` do not depend on the
    package being importable at their own sys.path root.
    """
    import os
    _vars = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    missing = [n for n in _vars if os.environ.get(n) != "1"]
    if missing:
        raise RuntimeError(
            f"{context}: registered execution environment not present. "
            "Reported results are only bitwise reproducible with "
            + ", ".join(f"{n}=1" for n in _vars)
            + f". Currently unset or different: {', '.join(missing)}."
        )



METHODS = (
    "harmonic_coop",
    "data_msga_sahni2019",
    "mhmt_pco_sahni2021",
    "spbp_zhao2025",
)
ADJUST = {"data_msga_sahni2019": 2, "mhmt_pco_sahni2021": 2}
PROFILES = {
    "balanced": {
        "tail_latency_weight": 0.50,
        "deadline_penalty": 8.0,
        "weight_network": 0.25,
        "weight_energy": 0.02,
    },
    "latency_critical": {
        "tail_latency_weight": 2.00,
        "deadline_penalty": 8.0,
        "weight_network": 0.125,
        "weight_energy": 0.01,
    },
    "deadline_critical": {
        "tail_latency_weight": 0.50,
        "deadline_penalty": 24.0,
        "weight_network": 0.25,
        "weight_energy": 0.02,
    },
    "energy_sensitive": {
        "tail_latency_weight": 0.25,
        "deadline_penalty": 8.0,
        "weight_network": 0.125,
        "weight_energy": 0.20,
    },
    "congestion_critical": {
        "tail_latency_weight": 0.50,
        "deadline_penalty": 8.0,
        "weight_network": 1.00,
        "weight_energy": 0.02,
    },
}


def run_one(scale: str, seed: int, profile: str, method: str) -> dict:
    if profile not in PROFILES:
        raise ValueError(profile)
    plant, hot = build_stage3_plant(scale, seed)
    tasks = generate_stage3_tasks(plant, hot, scale, 1.2, "high", seed)
    H = harmonic_basis(plant.cx)
    weights = dict(PROFILES[profile])
    kw = dict(engine_kwargs())
    kw.update(weights)
    if method == "harmonic_coop":
        policy = r6_certified_policy_kwargs(
            "harmonic", timeline_mode="execution_only", time_budget_s=0.1
        )
        policy.update(weights)
        kw.update(policy)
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
        })
        eng = WorkflowConstrainedPublishedEngineR4A8(
            plant, published_mode=method, solver_mode="harmonic",
            rng_seed=seed, precomputed_harmonic=H,
            adaptation_coordinate_passes=ADJUST.get(method, 0), **kw
        )
    t0 = perf_counter()
    batches = eng.run(tasks)
    row = result_record(
        campaign="r6_e2_objective_weight_robustness",
        scale=scale, seed=seed, method=method,
        plant=plant, batches=batches, runtime_s=perf_counter() - t0,
        extra={"profile": profile, **weights},
    )

    row["profile_objective"] = row["total_realised_objective"]
    return row


def main() -> None:
    _require_registered_environment("r6_e2_objective_weights.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--scales", nargs="+", default=["N30"])
    ap.add_argument("--profiles", nargs="+", default=list(PROFILES))
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    unknown_p = set(args.profiles) - set(PROFILES)
    unknown_m = set(args.methods) - set(METHODS)
    if unknown_p or unknown_m:
        raise ValueError(f"unknown profiles={unknown_p}, methods={unknown_m}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    done = set()
    if not old.empty:
        done = set(zip(old.scale, old.seed.astype(int), old.profile, old.method))
    jobs = [
        (scale, seed, profile, method)
        for scale in args.scales
        for seed in args.seeds
        for profile in args.profiles
        for method in args.methods
        if (scale, seed, profile, method) not in done
    ]
    rows = old.to_dict("records") if not old.empty else []
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as ex:
        futures = {ex.submit(run_one, *job): job for job in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            pd.DataFrame(rows).sort_values(
                ["scale", "profile", "seed", "method"]
            ).to_csv(out, index=False)
            print(
                f"[{i}/{len(jobs)}] {row['scale']} {row['profile']} "
                f"{row['seed']} {row['method']} J={row['profile_objective']:.6f}",
                flush=True,
            )
    pd.DataFrame(rows).sort_values(
        ["scale", "profile", "seed", "method"]
    ).to_csv(out, index=False)


if __name__ == "__main__":
    main()

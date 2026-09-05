from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
import pandas as pd
from harmonic_coop import DynamicHarmonicOffloadingEngine, harmonic_basis
from harmonic_coop.final_policy import r5a8_final_policy_kwargs, r6_certified_policy_kwargs
from r6_m5_common import result_record
from stage5b_configs import SCENARIOS, build_scenario_plant, generate_robust_tasks, engine_kwargs
from harmonic_coop.registered_environment import require_registered_environment

METHODS = ("harmonic_coop", "particular_control")


def run_one(scale: str, scenario: str, seed: int, method: str) -> dict:
    plant, hot, meta = build_scenario_plant(scale, scenario, seed)
    tasks = generate_robust_tasks(plant, hot, scale, scenario, seed)
    H = harmonic_basis(plant.cx)
    kw = dict(engine_kwargs())
    if method == "harmonic_coop":
        kw.update(r6_certified_policy_kwargs("harmonic", timeline_mode="execution_only", time_budget_s=0.1))
        solver_mode = "harmonic"
    elif method == "particular_control":
        kw.update(r5a8_final_policy_kwargs("particular", timeline_mode="execution_only"))
        solver_mode = "particular"
    else:
        raise ValueError(method)
    eng = DynamicHarmonicOffloadingEngine(
        plant, solver_mode=solver_mode, rng_seed=seed,
        precomputed_harmonic=H, **kw
    )
    t0 = perf_counter(); batches = eng.run(tasks); runtime = perf_counter() - t0
    return result_record(
        campaign="r6_m5b_robustness", scale=scale, seed=seed, method=method,
        plant=plant, batches=batches, runtime_s=runtime,
        extra={
            "scenario": scenario,
            "topology_family": meta.topology_family,
            "failed_server": meta.failed_server,
            "degraded_edges": ";".join(map(str, meta.degraded_edges)),
            "comparison_timeline": "execution_only_with_measured_decision_time",
        },
    )


def main() -> None:
    require_registered_environment("r6_m5b_robustness.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(6100, 6110)))
    ap.add_argument("--scales", nargs="+", default=["N30", "N60"])
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    done = set(zip(old.scale, old.scenario, old.seed.astype(int), old.method)) if not old.empty else set()
    rows = old.to_dict("records") if not old.empty else []
    jobs = [(s, c, seed, m) for s in args.scales for c in args.scenarios for seed in args.seeds for m in args.methods if (s,c,seed,m) not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(run_one, *job): job for job in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result(); rows.append(row)
            pd.DataFrame(rows).sort_values(["scale","scenario","seed","method"]).to_csv(out, index=False)
            print(f"[{i}/{len(jobs)}] {row['scale']} {row['scenario']} {row['seed']} {row['method']} score={row['total_base_realised_objective']:.4f}", flush=True)

if __name__ == "__main__":
    main()

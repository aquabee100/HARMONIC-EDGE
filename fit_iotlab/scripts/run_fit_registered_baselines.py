from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


METHODS = {
    "data_msga_sahni2019": {
        "label": "DATA-MSGA",
        "passes": 2,
    },
    "mhmt_pco_sahni2021": {
        "label": "MH-MT-PCO",
        "passes": 2,
    },
    "tors_li2025": {
        "label": "TORS",
        "passes": 0,
    },
    "maxmin_braun2001": {
        "label": "Max-Min",
        "passes": 0,
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def verify_frozen(root: Path) -> None:
    manifest_path = root / "freeze_manifest.json"

    records = json.loads(
        manifest_path.read_text()
    )

    bad = []

    for rel, info in records.items():
        p = root / rel

        if not p.exists():
            bad.append(
                f"{rel}: missing"
            )
            continue

        actual = sha256(p)
        expected = info["sha256"]

        if actual != expected:
            bad.append(
                f"{rel}: {actual} != {expected}"
            )

    if bad:
        raise RuntimeError(
            "Frozen-artifact verification failed:\n"
            + "\n".join(bad)
        )

    print(
        f"Frozen artifact verification: "
        f"PASS ({len(records)} files)"
    )


def decision_tables(decisions):
    batch_rows = []
    task_rows = []

    for b in decisions:

        batch_rows.append({
            "batch_id":
                b.batch_id,

            "task_ids":
                json.dumps(
                    list(b.task_ids)
                ),

            "placement":
                json.dumps(
                    list(b.placement)
                ),

            "solver_mode":
                b.solver_mode,

            "objective":
                b.objective,

            "realised_objective":
                b.realised_objective,

            "routing_objective":
                b.routing_objective,

            "routing_gain":
                b.routing_gain,

            "harmonic_opportunity":
                b.harmonic_opportunity,

            "decision_time_s":
                b.decision_time_s,

            "routing_solve_time_s":
                b.routing_solve_time_s,

            "nonrouting_decision_time_s":
                b.nonrouting_decision_time_s,

            "n_routing_solves":
                b.n_routing_solves,

            "beta_1":
                b.beta_1,

            "reduced_dimension":
                b.reduced_dimension,

            "full_dimension":
                b.full_dimension,

            "capacity_violation":
                b.capacity_violation,

            "equality_violation":
                b.equality_violation,

            "coordinate_iterations":
                b.coordinate_iterations,

            "pairwise_iterations":
                b.pairwise_iterations,

            "split_depth":
                b.split_depth,

            "original_batch_size":
                b.original_batch_size,
        })

        for d in b.decisions:

            task_rows.append({
                "batch_id":
                    b.batch_id,

                "task_id":
                    d.task_id,

                "workflow_id":
                    d.workflow_id,

                "source":
                    d.source,

                "server":
                    d.server,

                "arrival_s":
                    d.arrival,

                "deadline_s":
                    d.deadline,

                "pred_network_delay_s":
                    (
                        d.execution_network_delay
                        or d.network_delay
                    ),

                "pred_compute_wait_s":
                    d.compute_wait,

                "pred_completion_s":
                    (
                        d.execution_completion
                        or d.completion
                    ),

                "pred_latency_s":
                    (
                        d.execution_latency
                        or d.latency
                    ),

                "pred_met_deadline":
                    bool(
                        d.met_deadline_execution
                    ),

                "workflow_violation":
                    d.workflow_violation,
            })

    return (
        pd.DataFrame(batch_rows),
        pd.DataFrame(task_rows),
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--r7-root",
        required=True,
    )

    ap.add_argument(
        "--frozen-root",
        default="results/FIT_V2_FROZEN",
    )

    ap.add_argument(
        "--out-root",
        default="results/FIT_V2_BASELINES",
    )

    ap.add_argument(
        "--batch-size",
        type=int,
        default=3,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    args = ap.parse_args()

    frozen = Path(args.frozen_root)
    out_root = Path(args.out_root)
    r7_root = Path(args.r7_root)

    verify_frozen(frozen)

    src = r7_root / "source"

    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

    from harmonic_testbed import (
        load_manifest,
        build_measured_plant,
        load_tasks,
    )

    from harmonic_coop.hodge import (
        harmonic_basis,
    )

    from harmonic_coop.dynamic_offloading import (
        summarise_dynamic_run,
    )

    from harmonic_coop.published_baselines_r7 import (
        WorkflowConstrainedPublishedEngineR7,
    )





    common = {
        "batch_size":
            int(args.batch_size),

        "rng_seed":
            int(args.seed),

        "timeline_mode":
            "execution_only",


        "tail_latency_weight":
            0.5,


        "search_solver_tol":
            1e-3,

        "final_solver_tol":
            1e-8,


        "split_infeasible_batches":
            True,
    }

    manifest_path = (
        frozen /
        "physical_plant/manifest_fit.json"
    )

    links_path = (
        frozen /
        "physical_plant/links_fit_model.csv"
    )

    servers_path = (
        frozen /
        "physical_plant/servers_fit_model.csv"
    )

    manifest = load_manifest(
        manifest_path
    )

    summary_rows = []

    for regime in [
        "nominal",
        "tight",
        "very_tight",
    ]:

        task_path = (
            frozen /
            "workloads" /
            f"tasks_{regime}.csv"
        )

        for method, spec in METHODS.items():

            print()
            print(
                "=" * 72
            )
            print(
                f"{regime.upper()} :: "
                f"{spec['label']} "
                f"({method})"
            )
            print(
                f"coordinate passes = "
                f"{spec['passes']}"
            )
            print(
                "=" * 72
            )



            plant = build_measured_plant(
                manifest,
                links_path,
                servers_path,
                r7_root=r7_root,
            )

            tasks = load_tasks(
                task_path,
                r7_root=r7_root,
            )

            H = harmonic_basis(
                plant.cx
            )

            engine = (
                WorkflowConstrainedPublishedEngineR7(
                    plant=plant,

                    published_mode=method,


                    solver_mode="harmonic",

                    precomputed_harmonic=H,

                    adaptation_coordinate_passes=
                        int(spec["passes"]),

                    **common,
                )
            )

            decisions = engine.run(
                tasks
            )

            metrics = (
                summarise_dynamic_run(
                    decisions,
                    plant,
                )
            )

            batches, preds = (
                decision_tables(
                    decisions
                )
            )

            out = (
                out_root /
                regime /
                method
            )

            out.mkdir(
                parents=True,
                exist_ok=True,
            )

            batches.to_csv(
                out /
                "batch_decisions.csv",
                index=False,
            )

            preds.to_csv(
                out /
                "task_predictions.csv",
                index=False,
            )

            (
                out /
                "run_metrics.json"
            ).write_text(
                json.dumps(
                    metrics.__dict__,
                    indent=2,
                )
            )

            metadata = {
                "scope":
                    "registered_feasible",

                "method":
                    method,

                "label":
                    spec["label"],

                "coordinate_passes":
                    spec["passes"],

                "solver_mode":
                    "harmonic",

                "timeline_mode":
                    "execution_only",

                "batch_size":
                    args.batch_size,

                "seed":
                    args.seed,

                "tail_latency_weight":
                    0.5,

                "search_solver_tol":
                    1e-3,

                "final_solver_tol":
                    1e-8,

                "frozen_task_sha256":
                    sha256(task_path),

                "frozen_manifest_sha256":
                    sha256(manifest_path),

                "frozen_links_sha256":
                    sha256(links_path),

                "frozen_servers_sha256":
                    sha256(servers_path),
            }

            (
                out /
                "run_metadata.json"
            ).write_text(
                json.dumps(
                    metadata,
                    indent=2,
                )
            )

            miss_rate = float(
                (
                    ~preds[
                        "pred_met_deadline"
                    ]
                ).mean()
            )

            max_wf = float(
                preds[
                    "workflow_violation"
                ]
                .abs()
                .max()
            )

            summary_rows.append({
                "regime":
                    regime,

                "method":
                    method,

                "label":
                    spec["label"],

                "coordinate_passes":
                    spec["passes"],

                "n_tasks":
                    len(preds),

                "n_batches":
                    len(batches),

                "mean_batch_objective":
                    batches[
                        "objective"
                    ].mean(),

                "total_batch_objective":
                    batches[
                        "objective"
                    ].sum(),

                "deadline_miss_rate":
                    miss_rate,

                "mean_latency_s":
                    metrics.mean_latency,

                "p95_latency_s":
                    metrics.p95_latency,

                "mean_network_delay_s":
                    metrics.mean_network_delay,

                "mean_compute_wait_s":
                    metrics.mean_compute_wait,

                "max_link_utilisation":
                    metrics.max_link_utilisation,

                "mean_decision_time_s":
                    batches[
                        "decision_time_s"
                    ].mean(),

                "mean_routing_time_s":
                    batches[
                        "routing_solve_time_s"
                    ].mean(),

                "routing_solves":
                    int(
                        batches[
                            "n_routing_solves"
                        ].sum()
                    ),

                "capacity_violations":
                    metrics.capacity_violations,

                "workflow_violations":
                    metrics.workflow_violations,

                "max_workflow_residual":
                    max_wf,
            })

            print(
                "tasks              :",
                len(preds)
            )

            print(
                "batches            :",
                len(batches)
            )

            print(
                "mean J             :",
                f"{batches.objective.mean():.6f}"
            )

            print(
                "deadline miss rate :",
                f"{miss_rate:.6f}"
            )

            print(
                "p95 latency        :",
                f"{metrics.p95_latency:.6f} s"
            )

            print(
                "workflow violations:",
                metrics.workflow_violations
            )

            print(
                "capacity violations:",
                metrics.capacity_violations
            )

            print(
                "max wf residual    :",
                f"{max_wf:.3e}"
            )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        out_root /
        "registered_baseline_summary.csv",
        index=False,
    )

    print()
    print(
        "=== REGISTERED BASELINE SUMMARY ==="
    )

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )


if __name__ == "__main__":
    main()

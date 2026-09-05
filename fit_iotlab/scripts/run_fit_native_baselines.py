from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


METHODS = {
    "data_msga_sahni2019": ("DATA-MSGA", 2),
    "mhmt_pco_sahni2021": ("MH-MT-PCO", 2),
    "tors_li2025": ("TORS", 0),
    "maxmin_braun2001": ("Max-Min", 0),
}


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
        default="results/FIT_V2_NATIVE_BASELINES",
    )

    args = ap.parse_args()

    r7_root = Path(args.r7_root)
    frozen = Path(args.frozen_root)
    out_root = Path(args.out_root)

    src = r7_root / "source"
    sys.path.insert(0, str(src))

    from harmonic_testbed import (
        load_manifest,
        build_measured_plant,
        load_tasks,
    )

    from harmonic_coop.hodge import harmonic_basis

    from harmonic_coop.dynamic_offloading import (
        summarise_dynamic_run,
    )

    from harmonic_coop.published_baselines_r7 import (
        PublishedBaselineEngineR7,
    )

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

    rows = []

    for regime in [
        "nominal",
        "tight",
        "very_tight",
    ]:

        tasks_path = (
            frozen /
            "workloads" /
            f"tasks_{regime}.csv"
        )

        for method, (label, passes) in METHODS.items():

            print()
            print(
                "=" * 70
            )
            print(
                f"NATIVE {regime.upper()} :: "
                f"{label} ({method})"
            )
            print(
                "=" * 70
            )



            plant = build_measured_plant(
                manifest,
                links_path,
                servers_path,
                r7_root=r7_root,
            )

            tasks = load_tasks(
                tasks_path,
                r7_root=r7_root,
            )

            H = harmonic_basis(
                plant.cx
            )





            eng = PublishedBaselineEngineR7(
                plant=plant,
                published_mode=method,

                solver_mode="particular",

                batch_size=3,
                candidate_pool=None,
                rng_seed=0,
                precomputed_harmonic=H,

                adaptation_coordinate_passes=passes,

                pairwise_refinement=False,
                tail_latency_weight=0.5,

                search_solver_tol=1e-3,
                final_solver_tol=1e-8,

                split_infeasible_batches=True,
                timeline_mode="execution_only",
            )

            decisions = eng.run(
                tasks
            )

            metrics = summarise_dynamic_run(
                decisions,
                plant,
            )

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

                    "objective":
                        b.objective,

                    "routing_objective":
                        b.routing_objective,

                    "decision_time_s":
                        b.decision_time_s,

                    "routing_solve_time_s":
                        b.routing_solve_time_s,

                    "capacity_violation":
                        b.capacity_violation,

                    "equality_violation":
                        b.equality_violation,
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

                        "latency_s":
                            (
                                d.execution_latency
                                or d.latency
                            ),

                        "network_delay_s":
                            (
                                d.execution_network_delay
                                or d.network_delay
                            ),

                        "compute_wait_s":
                            d.compute_wait,

                        "met_deadline":
                            bool(
                                d.met_deadline_execution
                            ),

                        "workflow_violation":
                            d.workflow_violation,
                    })

            bdf = pd.DataFrame(
                batch_rows
            )

            tdf = pd.DataFrame(
                task_rows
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

            bdf.to_csv(
                out /
                "batch_decisions.csv",
                index=False,
            )

            tdf.to_csv(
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

            abs_wf = (
                tdf[
                    "workflow_violation"
                ]
                .abs()
            )

            violating = int(
                (abs_wf > 1e-8).sum()
            )

            rows.append({
                "regime":
                    regime,

                "method":
                    method,

                "label":
                    label,

                "tasks":
                    len(tdf),

                "batches":
                    len(bdf),

                "deadline_miss_rate":
                    float(
                        (
                            ~tdf[
                                "met_deadline"
                            ]
                        ).mean()
                    ),

                "mean_latency_s":
                    float(
                        tdf[
                            "latency_s"
                        ].mean()
                    ),

                "p95_latency_s":
                    float(
                        tdf[
                            "latency_s"
                        ].quantile(.95)
                    ),

                "mean_network_delay_s":
                    float(
                        tdf[
                            "network_delay_s"
                        ].mean()
                    ),

                "mean_compute_wait_s":
                    float(
                        tdf[
                            "compute_wait_s"
                        ].mean()
                    ),

                "mean_decision_ms":
                    float(
                        bdf[
                            "decision_time_s"
                        ].mean()
                        * 1000.0
                    ),

                "capacity_violations":
                    int(
                        metrics.capacity_violations
                    ),

                "workflow_violation_count":
                    violating,

                "workflow_violation_rate":
                    float(
                        violating /
                        max(len(tdf), 1)
                    ),

                "max_workflow_residual":
                    float(
                        abs_wf.max()
                    ),

                "mean_workflow_residual":
                    float(
                        abs_wf.mean()
                    ),
            })

            print(
                "tasks:",
                len(tdf)
            )

            print(
                "workflow violating tasks:",
                violating,
                "/",
                len(tdf)
            )

            print(
                "workflow violation rate:",
                f"{violating / max(len(tdf), 1):.6f}"
            )

            print(
                "max workflow residual:",
                f"{abs_wf.max():.9e}"
            )

            print(
                "mean workflow residual:",
                f"{abs_wf.mean():.9e}"
            )

            print(
                "capacity violations:",
                metrics.capacity_violations
            )

    df = pd.DataFrame(
        rows
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        out_root /
        "native_scope_audit.csv",
        index=False,
    )

    print()
    print(
        "=== FIT V2 NATIVE-SCOPE FEASIBILITY AUDIT ==="
    )

    print(
        df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )


if __name__ == "__main__":
    main()

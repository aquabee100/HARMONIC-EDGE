from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from harmonic_testbed import load_manifest, build_measured_plant, load_tasks


MODEL_TO_PHYSICAL = {
    0: 1,
    1: 17,
    2: 3,
    3: 4,
    4: 7,
    5: 8,
    6: 11,
    7: 14,
}

REGIMES = {
    "nominal": {
        "tasks": "results/FIT_V2_FROZEN/workloads/tasks_nominal.csv",
        "batch": "results/FIT_V2_ANYTIME/nominal_0p10/batch_decisions.csv",
        "pred": "results/FIT_PHYSICAL_PAIRED_INPUTS/HARMONIC/pred_nominal_harmonic.csv",
        "batch_sha256": "b3e618b213e7cbf84b4e02216ed0bad1ced3a665df0d4d64c43b70ffe4e876cd",
        "pred_sha256": "8740939a7fdcef2127d96ce79d1252ff189a56c6260b497076395bc439f6fb21",
    },
    "tight": {
        "tasks": "results/FIT_V2_FROZEN/workloads/tasks_tight.csv",
        "batch": "results/FIT_V2_ANYTIME/tight_0p10/batch_decisions.csv",
        "pred": "results/FIT_PHYSICAL_PAIRED_INPUTS/HARMONIC/pred_tight_harmonic.csv",
        "batch_sha256": "4268931e90c211ccf62c2bcc825b037e903839d7db194dff68b226dba0a7e89a",
        "pred_sha256": "df8b380ba4e819897c03a2151df271f333c991df74503b6faee205c4d40583db",
    },
    "very_tight": {
        "tasks": "results/FIT_V2_FROZEN/workloads/tasks_very_tight.csv",
        "batch": "results/FIT_V2_ANYTIME/very_tight_0p10/batch_decisions.csv",
        "pred": "results/FIT_PHYSICAL_PAIRED_INPUTS/HARMONIC/pred_very_tight_harmonic.csv",
        "batch_sha256": "3c01a7f0b2364149d980384a73207d73073591b9ac92bbf86c9012e7132c45f9",
        "pred_sha256": "ef1cea1a1ae6ad0e1681db4333cd63966a45a8001971300bc8b95f956209e834",
    },
}

EXACT_COLUMNS = [
    "batch_id",
    "task_id",
    "workflow_id",
    "source",
    "server",
    "pred_met_deadline",
]

FLOAT_COLUMNS = [
    "arrival_s",
    "deadline_s",
    "pred_network_delay_s",
    "pred_compute_wait_s",
    "pred_completion_s",
    "pred_latency_s",
    "workflow_violation",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_engine(plant, r7_root: Path):
    src = r7_root / "source"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

    from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine
    from harmonic_coop.final_policy import r6_certified_policy_kwargs
    from harmonic_coop.hodge import harmonic_basis

    kw = r6_certified_policy_kwargs(
        "harmonic",
        timeline_mode="execution_only",
        time_budget_s=0.10,
    )

    return DynamicHarmonicOffloadingEngine(
        plant=plant,
        solver_mode="harmonic",
        batch_size=3,
        candidate_pool=None,
        rng_seed=0,
        precomputed_harmonic=harmonic_basis(plant.cx),
        **{k: v for k, v in kw.items() if k != "candidate_pool"},
    )


def predictions_from_decisions(decisions):
    rows = []

    for batch in decisions:
        for d in batch.decisions:
            rows.append({
                "batch_id": batch.batch_id,
                "task_id": d.task_id,
                "workflow_id": d.workflow_id,
                "source": d.source,
                "server": d.server,
                "arrival_s": d.arrival,
                "deadline_s": d.deadline,
                "pred_network_delay_s":
                    d.execution_network_delay or d.network_delay,
                "pred_compute_wait_s": d.compute_wait,
                "pred_completion_s":
                    d.execution_completion or d.completion,
                "pred_latency_s":
                    d.execution_latency or d.latency,
                "pred_met_deadline": bool(d.met_deadline_execution),
                "workflow_violation": d.workflow_violation,
            })

    return pd.DataFrame(rows)


def verify_predictions(generated: pd.DataFrame, frozen: pd.DataFrame):
    g = generated.sort_values(
        ["batch_id", "task_id"]
    ).reset_index(drop=True)

    f = frozen.sort_values(
        ["batch_id", "task_id"]
    ).reset_index(drop=True)

    if len(g) != len(f):
        return False, {
            "reason": "row_count_mismatch",
            "generated_rows": len(g),
            "frozen_rows": len(f),
        }

    exact_failures = {}

    for col in EXACT_COLUMNS:
        a = g[col].to_numpy()
        b = f[col].to_numpy()
        if not np.array_equal(a, b):
            exact_failures[col] = int(np.sum(a != b))

    float_diffs = {}

    for col in FLOAT_COLUMNS:
        a = g[col].astype(float).to_numpy()
        b = f[col].astype(float).to_numpy()
        diff = np.abs(a - b)
        float_diffs[col] = float(np.max(diff))

    max_float_diff = max(float_diffs.values(), default=0.0)

    passed = (
        not exact_failures
        and max_float_diff <= 1e-10
    )

    return passed, {
        "exact_failures": exact_failures,
        "float_max_abs_diff": float_diffs,
        "max_float_abs_diff": max_float_diff,
    }


def verify_batches(decisions, frozen: pd.DataFrame):
    if len(decisions) != len(frozen):
        return False, {
            "reason": "batch_count_mismatch",
            "generated_batches": len(decisions),
            "frozen_batches": len(frozen),
        }

    placement_failures = []
    objective_diffs = []
    realised_diffs = []

    for batch, (_, ref) in zip(decisions, frozen.iterrows()):
        frozen_placement = tuple(
            int(x) for x in json.loads(ref["placement"])
        )

        if tuple(batch.placement) != frozen_placement:
            placement_failures.append({
                "batch_id": int(batch.batch_id),
                "generated": list(batch.placement),
                "frozen": list(frozen_placement),
            })

        objective_diffs.append(
            abs(float(batch.objective) - float(ref["objective"]))
        )

        realised_diffs.append(
            abs(
                float(batch.realised_objective)
                - float(ref["realised_objective"])
            )
        )

    max_objective_diff = max(objective_diffs, default=0.0)
    max_realised_diff = max(realised_diffs, default=0.0)

    passed = (
        not placement_failures
        and max_objective_diff <= 1e-10
        and max_realised_diff <= 1e-10
    )

    return passed, {
        "placement_failures": placement_failures,
        "max_objective_abs_diff": max_objective_diff,
        "max_realised_objective_abs_diff": max_realised_diff,
    }


def extract_regime(regime, cfg, plant, r7_root, outroot):
    print()
    print("=" * 72)
    print(regime.upper())
    print("=" * 72)

    tasks_path = Path(cfg["tasks"])
    batch_path = Path(cfg["batch"])
    pred_path = Path(cfg["pred"])

    actual_batch_hash = sha256(batch_path)
    actual_pred_hash = sha256(pred_path)

    print("frozen batch hash:", actual_batch_hash)
    print("frozen pred hash :", actual_pred_hash)

    if actual_batch_hash != cfg["batch_sha256"]:
        raise RuntimeError(
            f"{regime}: frozen batch SHA256 mismatch"
        )

    if actual_pred_hash != cfg["pred_sha256"]:
        raise RuntimeError(
            f"{regime}: frozen prediction SHA256 mismatch"
        )

    tasks = load_tasks(tasks_path, r7_root=r7_root)
    task_lookup = {int(t.task_id): t for t in tasks}

    engine = make_engine(plant, r7_root)

    print("control_fraction:", engine.control_fraction)
    print("running unchanged 100-ms controller...")

    decisions = engine.run(tasks)

    generated_pred = predictions_from_decisions(decisions)
    frozen_pred = pd.read_csv(pred_path)
    frozen_batch = pd.read_csv(batch_path)

    pred_ok, pred_report = verify_predictions(
        generated_pred,
        frozen_pred,
    )

    batch_ok, batch_report = verify_batches(
        decisions,
        frozen_batch,
    )

    print(
        "prediction_identity:",
        "PASS" if pred_ok else "FAIL",
    )
    print(
        "batch_identity:",
        "PASS" if batch_ok else "FAIL",
    )
    print(
        "max_prediction_float_diff:",
        pred_report.get("max_float_abs_diff"),
    )
    print(
        "max_objective_diff:",
        batch_report.get("max_objective_abs_diff"),
    )

    regime_out = outroot / regime
    regime_out.mkdir(parents=True, exist_ok=True)

    identity = {
        "regime": regime,
        "budget_s": 0.10,
        "solver_mode": "harmonic",
        "batch_size": 3,
        "rng_seed": 0,
        "timeline_mode": "execution_only",
        "control_fraction": float(engine.control_fraction),
        "frozen_prediction_sha256": actual_pred_hash,
        "frozen_batch_sha256": actual_batch_hash,
        "prediction_identity_pass": bool(pred_ok),
        "batch_identity_pass": bool(batch_ok),
        "prediction_report": pred_report,
        "batch_report": batch_report,
    }

    (regime_out / "identity_report.json").write_text(
        json.dumps(identity, indent=2),
        encoding="utf-8",
    )

    if not pred_ok or not batch_ok:
        raise RuntimeError(
            f"{regime}: identity verification FAILED; "
            "flows NOT accepted"
        )

    cx = plant.cx

    task_rows = []
    edge_rows = []

    X = []
    task_ids = []
    source_model = []
    server_model = []
    data_volume_mb = []
    workflow_id = []

    for batch in decisions:
        for d in batch.decisions:
            x = np.asarray(
                d.commodity_flow,
                dtype=np.float64,
            ).copy()

            if x.shape != (cx.n_edges,):
                raise RuntimeError(
                    f"task {d.task_id}: unexpected flow shape "
                    f"{x.shape}"
                )

            task = task_lookup[int(d.task_id)]

            commodity = engine._commodities(
                [task],
                [int(d.server)],
            )[0]

            node_residual = float(
                np.linalg.norm(
                    cx.B1 @ x
                    - np.asarray(commodity.b, dtype=float)
                )
            )

            if cx.n_faces:
                target = (
                    np.zeros(cx.n_faces)
                    if commodity.c is None
                    else np.asarray(
                        commodity.c,
                        dtype=float,
                    )
                )

                workflow_residual = float(
                    np.linalg.norm(
                        cx.B2.T @ x - target
                    )
                )
            else:
                workflow_residual = 0.0

            X.append(x)
            task_ids.append(int(d.task_id))
            source_model.append(int(d.source))
            server_model.append(int(d.server))
            data_volume_mb.append(float(d.data_volume))
            workflow_id.append(int(d.workflow_id))

            task_rows.append({
                "batch_id": int(batch.batch_id),
                "task_id": int(d.task_id),
                "workflow_id": int(d.workflow_id),
                "source_model": int(d.source),
                "source_physical":
                    MODEL_TO_PHYSICAL[int(d.source)],
                "server_model": int(d.server),
                "server_physical":
                    MODEL_TO_PHYSICAL[int(d.server)],
                "data_volume_mb":
                    float(d.data_volume),
                "control_fraction":
                    float(engine.control_fraction),
                "registered_control_volume_mb":
                    float(
                        engine.control_fraction
                        * d.data_volume
                    ),
                "node_balance_residual":
                    node_residual,
                "workflow_signature_residual":
                    workflow_residual,
                "n_nonzero_edges_1e12":
                    int(np.sum(np.abs(x) > 1e-12)),
                "l1_edge_volume":
                    float(np.sum(np.abs(x))),
            })

            for e, ((u, v), value) in enumerate(
                zip(cx.edges, x)
            ):
                u = int(u)
                v = int(v)
                value = float(value)
                magnitude = abs(value)

                if value > 1e-12:
                    sign = 1
                    frm = u
                    to = v
                elif value < -1e-12:
                    sign = -1
                    frm = v
                    to = u
                else:
                    sign = 0
                    frm = None
                    to = None

                edge_rows.append({
                    "batch_id": int(batch.batch_id),
                    "task_id": int(d.task_id),
                    "workflow_id": int(d.workflow_id),
                    "source_model": int(d.source),
                    "server_model": int(d.server),
                    "data_volume_mb":
                        float(d.data_volume),
                    "edge_index": int(e),
                    "stored_u_model": u,
                    "stored_v_model": v,
                    "signed_flow": value,
                    "abs_flow": magnitude,
                    "flow_over_task_volume":
                        magnitude
                        / max(
                            float(d.data_volume),
                            1e-15,
                        ),
                    "orientation_sign": sign,
                    "directed_from_model": frm,
                    "directed_to_model": to,
                    "directed_from_physical":
                        None
                        if frm is None
                        else MODEL_TO_PHYSICAL[frm],
                    "directed_to_physical":
                        None
                        if to is None
                        else MODEL_TO_PHYSICAL[to],
                    "active_1e12":
                        bool(magnitude > 1e-12),
                })

    X = np.vstack(X)

    pd.DataFrame(task_rows).to_csv(
        regime_out / "task_flow_summary.csv",
        index=False,
    )

    pd.DataFrame(edge_rows).to_csv(
        regime_out / "task_edge_flows.csv",
        index=False,
    )

    np.savez(
        regime_out / "commodity_flows_exact.npz",
        X=X,
        edges=np.asarray(cx.edges, dtype=np.int64),
        task_ids=np.asarray(task_ids, dtype=np.int64),
        source_model=np.asarray(
            source_model,
            dtype=np.int64,
        ),
        server_model=np.asarray(
            server_model,
            dtype=np.int64,
        ),
        data_volume_mb=np.asarray(
            data_volume_mb,
            dtype=np.float64,
        ),
        workflow_id=np.asarray(
            workflow_id,
            dtype=np.int64,
        ),
    )

    max_node = max(
        row["node_balance_residual"]
        for row in task_rows
    )

    max_workflow = max(
        row["workflow_signature_residual"]
        for row in task_rows
    )

    print("accepted_tasks:", X.shape[0])
    print("edges_per_flow:", X.shape[1])
    print("max_node_balance_residual:", max_node)
    print(
        "max_workflow_signature_residual:",
        max_workflow,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r7-root", required=True)
    ap.add_argument(
        "--outdir",
        default=(
            "results/FIT_WIRELESS_PATH_VALIDATION/"
            "results/harmonic_flow_extraction_100ms"
        ),
    )
    args = ap.parse_args()

    r7_root = Path(args.r7_root)
    outroot = Path(args.outdir)
    outroot.mkdir(parents=True, exist_ok=True)

    physical = Path(
        "results/FIT_V2_FROZEN/physical_plant"
    )

    manifest = load_manifest(
        physical / "manifest_fit.json"
    )

    plant = build_measured_plant(
        manifest,
        physical / "links_fit_model.csv",
        physical / "servers_fit_model.csv",
        r7_root=r7_root,
    )

    for regime, cfg in REGIMES.items():
        extract_regime(
            regime,
            cfg,
            plant,
            r7_root,
            outroot,
        )

    print()
    print("=== EXTRACTION COMPLETE ===")
    print(outroot)


if __name__ == "__main__":
    main()

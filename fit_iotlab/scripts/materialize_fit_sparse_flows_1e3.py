from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import qr
from scipy.optimize import linprog

from harmonic_testbed import load_manifest, build_measured_plant


R7_ROOT = Path(__file__).resolve().parents[2] / 'core'

INPUT_ROOT = Path(
    "results/FIT_WIRELESS_PATH_VALIDATION/results/"
    "harmonic_flow_extraction_100ms"
)

OUTPUT_ROOT = Path(
    "results/FIT_WIRELESS_PATH_VALIDATION/results/"
    "sparse_realization_1e3"
)

PHYSICAL = Path(
    "results/FIT_V2_FROZEN/physical_plant"
)

FREEZE = Path(
    "results/FIT_WIRELESS_PATH_VALIDATION/design/"
    "SPARSE_REALIZATION_1E3_FREEZE.txt"
)

EXPECTED_FREEZE_SHA256 = (
    "3afdfd1106de283680e267470802bf7ebb77988d52cd8adee34c3a358d7b8cfc"
)

THRESHOLD = 1e-3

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

EXPECTED_INPUT_HASHES = {
    "nominal": {
        "npz":
            "6195c07855840d248625bcc025e91d8d55bb657dd59953f9268bb1e867cc8db9",
        "summary":
            "82a42924471e760c48d8fbbc45dcdfb44529a331dd5408d6ee9e824db7f1985e",
    },
    "tight": {
        "npz":
            "14a70987b2bf6550ec3d1c7a348d965e3271b3428806fd9676a11f068ee056e1",
        "summary":
            "be2606f8be812815e427fe930512a30ed13df77929b6767788e8990c315e34d9",
    },
    "very_tight": {
        "npz":
            "676f23daaf1fa995d129cf68d5582ca07904bc9942082e6fe47d18432931b17e",
        "summary":
            "57fa9b41a8aeda2dd2fca807a2d390abea0e4eb0606885b2a2ad98538b1a33ad",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build_engine(plant):
    if str(R7_ROOT / "source") not in sys.path:
        sys.path.insert(0, str(R7_ROOT / "source"))

    from harmonic_coop.dynamic_offloading import (
        DynamicHarmonicOffloadingEngine,
    )
    from harmonic_coop.final_policy import (
        r6_certified_policy_kwargs,
    )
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
        **{
            k: v
            for k, v in kw.items()
            if k != "candidate_pool"
        },
    )


def solve_sparse_batch(
    X: np.ndarray,
    volumes: np.ndarray,
    A: np.ndarray,
    rank: int,
    batch_capacity: np.ndarray,
    smooth_eps: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    K, m = X.shape

    variable_map: list[tuple[int, int]] = []
    supports: list[np.ndarray] = []

    for k in range(K):
        vol = max(float(volumes[k]), 1e-15)

        support = np.flatnonzero(
            np.abs(X[k]) / vol >= THRESHOLD
        )

        supports.append(support)

        for e in support:
            variable_map.append((k, int(e)))

    n = len(variable_map)
    nvar = 2 * n

    zref = np.asarray(
        [X[k, e] for k, e in variable_map],
        dtype=float,
    )

    original_l1 = np.sum(np.abs(X), axis=1)

    c = np.zeros(nvar)

    for j, (k, _e) in enumerate(variable_map):
        c[n + j] = (
            1.0
            / max(float(original_l1[k]), 1e-15)
        )


    E = np.zeros((K * rank, nvar))
    beq = np.zeros(K * rank)

    for k in range(K):
        r0 = k * rank
        r1 = (k + 1) * rank
        beq[r0:r1] = A @ X[k]

    for j, (k, e) in enumerate(variable_map):
        r0 = k * rank
        r1 = (k + 1) * rank
        E[r0:r1, j] = A[:, e]


    Cabs = np.zeros((m, nvar))
    bounds: list[tuple[float | None, float | None]] = []

    for j, (k, e) in enumerate(variable_map):
        value = float(X[k, e])

        if value > 0:
            bounds.append((0.0, None))
            Cabs[e, j] = 1.0

        elif value < 0:
            bounds.append((None, 0.0))
            Cabs[e, j] = -1.0

        else:
            bounds.append((0.0, 0.0))


    bounds.extend([(0.0, None)] * n)

    conservative_capacity = (
        batch_capacity - K * smooth_eps
    )

    if np.any(conservative_capacity <= 0):
        raise RuntimeError(
            "non-positive conservative batch capacity"
        )

    D1 = np.zeros((n, nvar))
    D2 = np.zeros((n, nvar))

    for j in range(n):

        D1[j, j] = 1.0
        D1[j, n + j] = -1.0


        D2[j, j] = -1.0
        D2[j, n + j] = -1.0

    Aub = np.vstack([
        Cabs,
        D1,
        D2,
    ])

    bub = np.concatenate([
        conservative_capacity,
        zref,
        -zref,
    ])

    result = linprog(
        c=c,
        A_ub=Aub,
        b_ub=bub,
        A_eq=E,
        b_eq=beq,
        bounds=bounds,
        method="highs",
    )

    if not result.success:
        raise RuntimeError(
            "normalized-L1 sparse LP failed: "
            + result.message
        )

    z = result.x[:n]

    Y = np.zeros_like(X)

    for value, (k, e) in zip(z, variable_map):
        Y[k, e] = value

    return Y, supports


def main():
    freeze_hash = sha256(FREEZE)

    if freeze_hash != EXPECTED_FREEZE_SHA256:
        raise RuntimeError(
            "sparse-realization freeze hash mismatch"
        )

    manifest = load_manifest(
        PHYSICAL / "manifest_fit.json"
    )

    plant = build_measured_plant(
        manifest,
        PHYSICAL / "links_fit_model.csv",
        PHYSICAL / "servers_fit_model.csv",
        r7_root=R7_ROOT,
    )

    engine = build_engine(plant)

    cx = plant.cx

    A_full = np.vstack([
        cx.B1,
        cx.B2.T,
    ])


    _, R, piv = qr(
        A_full.T,
        mode="economic",
        pivoting=True,
    )

    diag = np.abs(np.diag(R))

    tol = (
        max(A_full.shape)
        * np.finfo(float).eps
        * max(float(diag.max()), 1.0)
    )

    rank = int(np.sum(diag > tol))
    row_idx = np.sort(piv[:rank])

    A = A_full[row_idx, :]

    batch_capacity = engine._batch_capacity()
    smooth_eps = float(engine.smooth_eps)

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    top_provenance = {
        "status":
            "MATERIALIZED_FROM_FROZEN_1E3_REALIZATION_RULE",
        "threshold_relative_to_task_volume":
            THRESHOLD,
        "freeze_sha256":
            freeze_hash,
        "smooth_eps":
            smooth_eps,
        "routing_window":
            float(engine.routing_window),
        "control_fraction":
            float(engine.control_fraction),
        "equality_rows_full":
            int(A_full.shape[0]),
        "equality_rank":
            int(rank),
        "solver":
            "scipy.optimize.linprog(method='highs')",
        "objective":
            "sum_k ||xhat_k-x_k||_1 / ||x_k||_1",
        "python_version":
            platform.python_version(),
        "numpy_version":
            np.__version__,
        "pandas_version":
            pd.__version__,
        "scipy_version":
            scipy.__version__,
        "regimes": {},
    }

    for regime in (
        "nominal",
        "tight",
        "very_tight",
    ):
        print()
        print("=" * 72)
        print(regime.upper())
        print("=" * 72)

        inp = INPUT_ROOT / regime
        out = OUTPUT_ROOT / regime

        out.mkdir(
            parents=True,
            exist_ok=True,
        )

        npz_path = (
            inp / "commodity_flows_exact.npz"
        )

        summary_path = (
            inp / "task_flow_summary.csv"
        )

        npz_hash = sha256(npz_path)
        summary_hash = sha256(summary_path)

        if (
            npz_hash
            != EXPECTED_INPUT_HASHES[regime]["npz"]
        ):
            raise RuntimeError(
                f"{regime}: exact NPZ hash mismatch"
            )

        if (
            summary_hash
            != EXPECTED_INPUT_HASHES[regime]["summary"]
        ):
            raise RuntimeError(
                f"{regime}: summary hash mismatch"
            )

        z = np.load(npz_path)

        X = np.asarray(
            z["X"],
            dtype=np.float64,
        )

        task_ids = np.asarray(
            z["task_ids"],
            dtype=np.int64,
        )

        sources = np.asarray(
            z["source_model"],
            dtype=np.int64,
        )

        servers = np.asarray(
            z["server_model"],
            dtype=np.int64,
        )

        volumes = np.asarray(
            z["data_volume_mb"],
            dtype=np.float64,
        )

        workflows = np.asarray(
            z["workflow_id"],
            dtype=np.int64,
        )

        summary = pd.read_csv(
            summary_path
        )

        task_index = {
            int(task_id): i
            for i, task_id
            in enumerate(task_ids)
        }

        Yall = np.zeros_like(X)

        task_rows = []
        edge_rows = []
        batch_rows = []

        for batch_id, g in summary.groupby(
            "batch_id",
            sort=True,
        ):
            ids = [
                int(v)
                for v in g["task_id"].tolist()
            ]

            idx = [
                task_index[v]
                for v in ids
            ]

            Xb = X[idx]
            Vb = volumes[idx]

            Yb, supports = solve_sparse_batch(
                Xb,
                Vb,
                A,
                rank,
                batch_capacity,
                smooth_eps,
            )

            Yall[idx] = Yb

            smooth_load = np.sum(
                np.sqrt(
                    Yb * Yb
                    + smooth_eps * smooth_eps
                ),
                axis=0,
            )

            physical_load = np.sum(
                np.abs(Yb),
                axis=0,
            )

            conservative_load = (
                physical_load
                + len(idx) * smooth_eps
            )

            smooth_cap_violation = float(
                np.max(
                    np.maximum(
                        smooth_load
                        - batch_capacity,
                        0.0,
                    )
                )
            )

            physical_cap_violation = float(
                np.max(
                    np.maximum(
                        physical_load
                        - batch_capacity,
                        0.0,
                    )
                )
            )

            batch_rows.append({
                "batch_id":
                    int(batch_id),
                "n_tasks":
                    len(idx),
                "max_smoothed_utilisation":
                    float(
                        np.max(
                            smooth_load
                            / batch_capacity
                        )
                    ),
                "max_physical_utilisation":
                    float(
                        np.max(
                            physical_load
                            / batch_capacity
                        )
                    ),
                "max_smoothed_capacity_violation":
                    smooth_cap_violation,
                "max_physical_capacity_violation":
                    physical_cap_violation,
                "min_conservative_capacity_slack":
                    float(
                        np.min(
                            batch_capacity
                            - conservative_load
                        )
                    ),
            })

            if smooth_cap_violation > 1e-12:
                raise RuntimeError(
                    f"{regime} batch {batch_id}: "
                    "smoothed capacity violated"
                )

            for local_k, global_i in enumerate(idx):
                x = X[global_i]
                y = Yall[global_i]

                vol = max(
                    float(volumes[global_i]),
                    1e-15,
                )

                equality_residual = float(
                    np.linalg.norm(
                        A_full @ y
                        - A_full @ x
                    )
                    / vol
                )

                active = (
                    np.abs(y) > 1e-12
                )

                sign_flips = int(
                    np.sum(
                        active
                        & (
                            np.sign(y)
                            != np.sign(x)
                        )
                    )
                )

                if equality_residual > 1e-10:
                    raise RuntimeError(
                        f"{regime} task "
                        f"{task_ids[global_i]}: "
                        "equality residual too large"
                    )

                if sign_flips != 0:
                    raise RuntimeError(
                        f"{regime} task "
                        f"{task_ids[global_i]}: "
                        "direction reversal"
                    )

                original_support = int(
                    np.sum(
                        np.abs(x) / vol
                        >= THRESHOLD
                    )
                )

                realised_support = int(
                    np.sum(active)
                )

                task_rows.append({
                    "batch_id":
                        int(batch_id),
                    "task_id":
                        int(task_ids[global_i]),
                    "workflow_id":
                        int(workflows[global_i]),
                    "source_model":
                        int(sources[global_i]),
                    "source_physical":
                        MODEL_TO_PHYSICAL[
                            int(sources[global_i])
                        ],
                    "server_model":
                        int(servers[global_i]),
                    "server_physical":
                        MODEL_TO_PHYSICAL[
                            int(servers[global_i])
                        ],
                    "data_volume_mb":
                        float(volumes[global_i]),
                    "threshold_relative":
                        THRESHOLD,
                    "retained_support":
                        original_support,
                    "realised_support":
                        realised_support,
                    "relative_l1_change":
                        float(
                            np.sum(
                                np.abs(y - x)
                            )
                            / max(
                                np.sum(np.abs(x)),
                                1e-15,
                            )
                        ),
                    "relative_l2_change":
                        float(
                            np.linalg.norm(y - x)
                            / max(
                                np.linalg.norm(x),
                                1e-15,
                            )
                        ),
                    "max_coefficient_change_over_volume":
                        float(
                            np.max(
                                np.abs(y - x)
                            )
                            / vol
                        ),
                    "equality_residual_over_volume":
                        equality_residual,
                    "sign_reversals":
                        sign_flips,
                })

                for e, value in enumerate(y):
                    if abs(value) <= 1e-12:
                        continue

                    u, v = cx.edges[e]
                    u = int(u)
                    v = int(v)
                    value = float(value)

                    if value > 0:
                        frm = u
                        to = v
                    else:
                        frm = v
                        to = u

                    edge_rows.append({
                        "batch_id":
                            int(batch_id),
                        "task_id":
                            int(task_ids[global_i]),
                        "workflow_id":
                            int(workflows[global_i]),
                        "edge_index":
                            int(e),
                        "stored_u_model":
                            u,
                        "stored_v_model":
                            v,
                        "signed_flow":
                            value,
                        "abs_flow":
                            abs(value),
                        "flow_over_task_volume":
                            abs(value) / vol,
                        "directed_from_model":
                            frm,
                        "directed_to_model":
                            to,
                        "directed_from_physical":
                            MODEL_TO_PHYSICAL[frm],
                        "directed_to_physical":
                            MODEL_TO_PHYSICAL[to],
                    })


        if not np.all(np.isfinite(Yall)):
            raise RuntimeError(
                f"{regime}: non-finite sparse flow"
            )


        np.save(
            out / "sparse_flows_1e3.npy",
            Yall,
            allow_pickle=False,
        )

        metadata = pd.DataFrame({
            "row_index":
                np.arange(
                    len(task_ids),
                    dtype=int,
                ),
            "task_id":
                task_ids,
            "workflow_id":
                workflows,
            "source_model":
                sources,
            "source_physical":
                [
                    MODEL_TO_PHYSICAL[int(v)]
                    for v in sources
                ],
            "server_model":
                servers,
            "server_physical":
                [
                    MODEL_TO_PHYSICAL[int(v)]
                    for v in servers
                ],
            "data_volume_mb":
                volumes,
        })

        metadata.to_csv(
            out / "flow_metadata.csv",
            index=False,
            float_format="%.17g",
        )

        pd.DataFrame(task_rows).to_csv(
            out / "task_realization_audit.csv",
            index=False,
            float_format="%.17g",
        )

        pd.DataFrame(edge_rows).to_csv(
            out / "sparse_edge_flows.csv",
            index=False,
            float_format="%.17g",
        )

        pd.DataFrame(batch_rows).to_csv(
            out / "batch_realization_audit.csv",
            index=False,
            float_format="%.17g",
        )

        top_provenance["regimes"][regime] = {
            "input_exact_flow_sha256":
                npz_hash,
            "input_task_summary_sha256":
                summary_hash,
            "n_tasks":
                int(len(task_ids)),
            "n_edges":
                int(cx.n_edges),
            "max_equality_residual_over_volume":
                float(
                    max(
                        row[
                            "equality_residual_over_volume"
                        ]
                        for row in task_rows
                    )
                ),
            "max_smoothed_capacity_violation":
                float(
                    max(
                        row[
                            "max_smoothed_capacity_violation"
                        ]
                        for row in batch_rows
                    )
                ),
            "direction_reversals":
                int(
                    sum(
                        row["sign_reversals"]
                        for row in task_rows
                    )
                ),
            "realised_support_min":
                int(
                    min(
                        row["realised_support"]
                        for row in task_rows
                    )
                ),
            "realised_support_median":
                float(
                    np.median(
                        [
                            row["realised_support"]
                            for row in task_rows
                        ]
                    )
                ),
            "realised_support_max":
                int(
                    max(
                        row["realised_support"]
                        for row in task_rows
                    )
                ),
        }

        print(
            "tasks:",
            len(task_rows),
        )
        print(
            "active sparse edge rows:",
            len(edge_rows),
        )
        print(
            "support min/median/max:",
            min(
                row["realised_support"]
                for row in task_rows
            ),
            float(
                np.median(
                    [
                        row["realised_support"]
                        for row in task_rows
                    ]
                )
            ),
            max(
                row["realised_support"]
                for row in task_rows
            ),
        )
        print(
            "max equality residual:",
            max(
                row[
                    "equality_residual_over_volume"
                ]
                for row in task_rows
            ),
        )

    provenance_path = (
        OUTPUT_ROOT / "PROVENANCE.json"
    )

    provenance_path.write_text(
        json.dumps(
            top_provenance,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=== MATERIALIZATION COMPLETE ===")
    print(OUTPUT_ROOT)

    print()
    print("=== OUTPUT SHA256 ===")

    for path in sorted(
        p
        for p in OUTPUT_ROOT.rglob("*")
        if p.is_file()
    ):
        print(
            sha256(path),
            path,
        )


if __name__ == "__main__":
    main()

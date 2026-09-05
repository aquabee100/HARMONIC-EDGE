from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from harmonic_testbed import load_manifest, build_measured_plant


R7_ROOT = Path(__file__).resolve().parents[2] / 'core'

INPUT_ROOT = Path(
    "results/FIT_WIRELESS_PATH_VALIDATION/results/"
    "sparse_realization_1e3"
)

OUTPUT_ROOT = Path(
    "results/FIT_WIRELESS_PATH_VALIDATION/results/"
    "decomposed_routes_1e3"
)

PHYSICAL = Path(
    "results/FIT_V2_FROZEN/physical_plant"
)

SEMANTICS_FREEZE = Path(
    "results/FIT_WIRELESS_PATH_VALIDATION/design/"
    "DECOMPOSITION_SEMANTICS_FREEZE.txt"
)

EXPECTED_SEMANTICS_SHA256 = (
    "361879e8ba6deb78f16d72b73ae9124149fa0be8118e2cf0c6a6ff4f313bd53e"
)

EXPECTED_SPARSE_HASHES = {
    "nominal":
        "92ca725738a19c1d5d61c5def23247cbea21a4765b152206cde8e42005da177f",
    "tight":
        "5069cce40f4832164bf5a0d03550dc679a442969df0a68884b8dbaf78b54b3b3",
    "very_tight":
        "8ade9fc7f0dca86da6a6e059f1d170aaea0d7d7e2d47dad613dd7f020fab6888",
}

EXPECTED_METADATA_HASHES = {
    "nominal":
        "1d6259fdb95cb6d8fe19650741b8de51a8f94cae570fc736180fec3661554cd7",
    "tight":
        "83be77aa0a2223946e987616171476f90076f563481b09c4132eac26e09492af",
    "very_tight":
        "4f595c62300f18dc9fe7c03a0e34ba686f2fcbdd188446cc071a0c68b3bf3403",
}

EXPECTED_TASK_AUDIT_HASHES = {
    "nominal":
        "7e627169fff784e0d54f9502834810160d5e9e55307ec17b766172210fda3ea9",
    "tight":
        "7175dd1adebfd38d84e77fb4b7355e41aebcdd16dce7f6b951722b363d076bf2",
    "very_tight":
        "65303cf172ed62da6d5441643f479784c01b870618428503814b4df07f4cacf9",
}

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

ACTIVE_TOL = 1e-12


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


manifest = load_manifest(
    PHYSICAL / "manifest_fit.json"
)

plant = build_measured_plant(
    manifest,
    PHYSICAL / "links_fit_model.csv",
    PHYSICAL / "servers_fit_model.csv",
    r7_root=R7_ROOT,
)

cx = plant.cx
N = plant.n_nodes
M = cx.n_edges


def directed_edge(y: np.ndarray, e: int) -> tuple[int, int]:
    u, v = cx.edges[e]
    u, v = int(u), int(v)

    if y[e] > 0:
        return u, v
    return v, u


def adjacency(y: np.ndarray, residual: np.ndarray):
    adj = {u: [] for u in range(N)}

    for e in range(M):
        if residual[e] <= ACTIVE_TOL:
            continue

        u, v = directed_edge(y, e)
        adj[u].append((e, v))

    for u in adj:
        adj[u].sort(key=lambda z: (z[0], z[1]))

    return adj


def find_path(
    y: np.ndarray,
    residual: np.ndarray,
    source: int,
    sink: int,
):
    adj = adjacency(y, residual)

    q = deque([source])
    parent = {source: None}

    while q:
        u = q.popleft()

        if u == sink:
            break

        for e, v in adj[u]:
            if v in parent:
                continue

            parent[v] = (u, e)
            q.append(v)

    if sink not in parent:
        return None

    edges = []
    cur = sink

    while cur != source:
        prev, e = parent[cur]
        edges.append(e)
        cur = prev

    return list(reversed(edges))


def find_cycle(
    y: np.ndarray,
    residual: np.ndarray,
):
    adj = adjacency(y, residual)

    state = [0] * N
    parent_node = [-1] * N
    parent_edge = [-1] * N

    def dfs(u):
        state[u] = 1

        for e, v in adj[u]:
            if state[v] == 0:
                parent_node[v] = u
                parent_edge[v] = e

                result = dfs(v)
                if result is not None:
                    return result

            elif state[v] == 1:
                edges = []
                cur = u

                while cur != v:
                    pe = parent_edge[cur]

                    if pe < 0:
                        raise RuntimeError(
                            "cycle reconstruction failure"
                        )

                    edges.append(pe)
                    cur = parent_node[cur]

                edges.reverse()
                return edges + [e]

        state[u] = 2
        return None

    for start in range(N):
        if state[start] == 0:
            result = dfs(start)

            if result is not None:
                return result

    return None


def route_nodes(
    y: np.ndarray,
    edges: list[int] | tuple[int, ...],
):
    if not edges:
        raise RuntimeError("empty component")

    u0, v0 = directed_edge(y, int(edges[0]))

    nodes = [u0, v0]
    current = v0

    for e in edges[1:]:
        u, v = directed_edge(y, int(e))

        if u != current:
            raise RuntimeError(
                f"non-contiguous component: expected {current}, got {u}"
            )

        nodes.append(v)
        current = v

    return nodes


def vector_from_component(
    y: np.ndarray,
    edges,
    weight: float,
):
    z = np.zeros_like(y)

    for e in edges:
        z[e] = np.sign(y[e]) * weight

    return z


def decompose(
    y: np.ndarray,
    source: int,
    sink: int,
    volume: float,
):
    residual = np.abs(y).copy()
    residual[residual <= ACTIVE_TOL] = 0.0

    path_components = []
    cycle_components = []

    P = np.zeros_like(y)
    C = np.zeros_like(y)

    remaining = float(volume)

    path_tol = max(
        1e-13,
        1e-11 * float(volume),
    )

    while remaining > path_tol:
        edges = find_path(
            y,
            residual,
            source,
            sink,
        )

        if edges is None:
            raise RuntimeError(
                f"no source->sink path; remaining={remaining}"
            )

        bottleneck = min(
            residual[e]
            for e in edges
        )

        weight = min(
            bottleneck,
            remaining,
        )

        z = vector_from_component(
            y,
            edges,
            weight,
        )

        P += z

        for e in edges:
            residual[e] -= weight

            if residual[e] <= ACTIVE_TOL:
                residual[e] = 0.0

        path_components.append(
            {
                "edges": tuple(edges),
                "weight": float(weight),
            }
        )

        remaining -= weight

        if abs(remaining) <= path_tol:
            remaining = 0.0

    while np.max(residual) > ACTIVE_TOL:
        edges = find_cycle(
            y,
            residual,
        )

        if edges is None:
            if np.max(residual) <= 100 * ACTIVE_TOL:
                residual[:] = 0.0
                break

            raise RuntimeError(
                "residual flow is not decomposable into a directed cycle"
            )

        weight = min(
            residual[e]
            for e in edges
        )

        z = vector_from_component(
            y,
            edges,
            weight,
        )

        C += z

        for e in edges:
            residual[e] -= weight

            if residual[e] <= ACTIVE_TOL:
                residual[e] = 0.0

        cycle_components.append(
            {
                "edges": tuple(edges),
                "weight": float(weight),
            }
        )

    return path_components, cycle_components, P, C


def main():
    if sha256(SEMANTICS_FREEZE) != EXPECTED_SEMANTICS_SHA256:
        raise RuntimeError(
            "decomposition semantics freeze hash mismatch"
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    provenance = {
        "status":
            "MATERIALIZED_FROM_FROZEN_DECOMPOSITION_SEMANTICS",
        "semantics_freeze_sha256":
            EXPECTED_SEMANTICS_SHA256,
        "active_tolerance":
            ACTIVE_TOL,
        "regimes": {},
    }

    global_paths = 0
    global_cycles = 0

    for regime in (
        "nominal",
        "tight",
        "very_tight",
    ):
        inp = INPUT_ROOT / regime
        out = OUTPUT_ROOT / regime

        out.mkdir(
            parents=True,
            exist_ok=True,
        )

        flow_path = (
            inp / "sparse_flows_1e3.npy"
        )

        metadata_path = (
            inp / "flow_metadata.csv"
        )

        task_audit_path = (
            inp / "task_realization_audit.csv"
        )

        if sha256(flow_path) != EXPECTED_SPARSE_HASHES[regime]:
            raise RuntimeError(
                f"{regime}: sparse flow hash mismatch"
            )

        if sha256(metadata_path) != EXPECTED_METADATA_HASHES[regime]:
            raise RuntimeError(
                f"{regime}: metadata hash mismatch"
            )

        if sha256(task_audit_path) != EXPECTED_TASK_AUDIT_HASHES[regime]:
            raise RuntimeError(
                f"{regime}: task audit hash mismatch"
            )

        Y = np.load(
            flow_path,
            allow_pickle=False,
        )

        meta = pd.read_csv(
            metadata_path
        ).sort_values(
            "row_index"
        ).reset_index(drop=True)

        task_audit = pd.read_csv(
            task_audit_path
        )

        batch_lookup = {
            int(row.task_id): int(row.batch_id)
            for _, row in task_audit.iterrows()
        }

        component_rows = []
        audit_rows = []
        vectors = []

        component_row = 0

        for i in range(len(meta)):
            y = np.asarray(
                Y[i],
                dtype=np.float64,
            )

            task_id = int(
                meta.loc[i, "task_id"]
            )

            workflow_id = int(
                meta.loc[i, "workflow_id"]
            )

            source = int(
                meta.loc[i, "source_model"]
            )

            sink = int(
                meta.loc[i, "server_model"]
            )

            volume = float(
                meta.loc[i, "data_volume_mb"]
            )

            paths, cycles, P, C = decompose(
                y,
                source,
                sink,
                volume,
            )

            reconstruction = P + C

            recon_linf = float(
                np.max(
                    np.abs(
                        reconstruction - y
                    )
                )
                / max(volume, 1e-15)
            )

            path_sum = float(
                sum(
                    c["weight"]
                    for c in paths
                )
            )

            if abs(path_sum - volume) > max(
                1e-12,
                1e-10 * volume,
            ):
                raise RuntimeError(
                    f"{regime} task {task_id}: "
                    "path coefficients do not sum to task volume"
                )

            if recon_linf > 1e-10:
                raise RuntimeError(
                    f"{regime} task {task_id}: "
                    f"reconstruction residual {recon_linf}"
                )

            batch_id = batch_lookup[task_id]

            task_component_start = component_row

            for component_type, components in (
                ("path", paths),
                ("cycle", cycles),
            ):
                for local_id, component in enumerate(components):
                    edges = [
                        int(e)
                        for e in component["edges"]
                    ]

                    nodes = route_nodes(
                        y,
                        edges,
                    )

                    if component_type == "path":
                        if nodes[0] != source:
                            raise RuntimeError(
                                "path does not begin at source"
                            )

                        if nodes[-1] != sink:
                            raise RuntimeError(
                                "path does not terminate at server"
                            )

                    else:
                        if nodes[0] != nodes[-1]:
                            raise RuntimeError(
                                "cycle is not closed"
                            )

                    physical_nodes = [
                        MODEL_TO_PHYSICAL[int(v)]
                        for v in nodes
                    ]

                    weight = float(
                        component["weight"]
                    )

                    vec = vector_from_component(
                        y,
                        edges,
                        weight,
                    )

                    vectors.append(vec)

                    component_rows.append(
                        {
                            "component_row":
                                component_row,

                            "batch_id":
                                batch_id,

                            "task_row":
                                i,

                            "task_id":
                                task_id,

                            "workflow_id":
                                workflow_id,

                            "source_model":
                                source,

                            "source_physical":
                                MODEL_TO_PHYSICAL[source],

                            "server_model":
                                sink,

                            "server_physical":
                                MODEL_TO_PHYSICAL[sink],

                            "component_type":
                                component_type,

                            "component_id":
                                (
                                    f"P{local_id:02d}"
                                    if component_type == "path"
                                    else f"C{local_id:02d}"
                                ),

                            "coefficient_mb":
                                weight,

                            "coefficient_over_task_volume":
                                weight
                                / max(volume, 1e-15),

                            "hop_count":
                                len(edges),

                            "edge_indices":
                                json.dumps(
                                    edges,
                                    separators=(",", ":"),
                                ),

                            "model_nodes":
                                json.dumps(
                                    nodes,
                                    separators=(",", ":"),
                                ),

                            "physical_nodes":
                                json.dumps(
                                    physical_nodes,
                                    separators=(",", ":"),
                                ),
                        }
                    )

                    component_row += 1

            if cx.n_faces:
                total_sig = cx.B2.T @ y
                path_sig = cx.B2.T @ P
                cycle_sig = cx.B2.T @ C

                sig_recon = float(
                    np.linalg.norm(
                        path_sig + cycle_sig - total_sig
                    )
                    / max(volume, 1e-15)
                )
            else:
                sig_recon = 0.0

            audit_rows.append(
                {
                    "batch_id":
                        batch_id,

                    "task_row":
                        i,

                    "task_id":
                        task_id,

                    "n_paths":
                        len(paths),

                    "n_cycles":
                        len(cycles),

                    "component_row_start":
                        task_component_start,

                    "component_row_end_exclusive":
                        component_row,

                    "path_coefficient_sum_mb":
                        path_sum,

                    "path_coefficient_sum_over_volume":
                        path_sum
                        / max(volume, 1e-15),

                    "cycle_coefficient_sum_mb":
                        float(
                            sum(
                                c["weight"]
                                for c in cycles
                            )
                        ),

                    "reconstruction_linf_over_volume":
                        recon_linf,

                    "path_B1_residual_over_volume":
                        float(
                            np.linalg.norm(
                                cx.B1 @ P
                                - cx.B1 @ y
                            )
                            / max(volume, 1e-15)
                        ),

                    "cycle_B1_residual_over_volume":
                        float(
                            np.linalg.norm(
                                cx.B1 @ C
                            )
                            / max(volume, 1e-15)
                        ),

                    "workflow_signature_reconstruction_over_volume":
                        sig_recon,
                }
            )

        component_df = pd.DataFrame(
            component_rows
        )

        audit_df = pd.DataFrame(
            audit_rows
        )

        component_df.to_csv(
            out / "components.csv",
            index=False,
            float_format="%.17g",
        )

        audit_df.to_csv(
            out / "task_decomposition_audit.csv",
            index=False,
            float_format="%.17g",
        )

        component_vectors = np.asarray(
            vectors,
            dtype=np.float64,
        )

        np.save(
            out / "component_edge_vectors.npy",
            component_vectors,
            allow_pickle=False,
        )


        reconstructed = np.zeros_like(Y)

        for row_index, row in component_df.iterrows():
            task_row = int(row["task_row"])
            reconstructed[task_row] += component_vectors[row_index]

        reconstruction_error = float(
            np.max(
                np.abs(
                    reconstructed - Y
                )
            )
        )

        if reconstruction_error > 1e-12:
            raise RuntimeError(
                f"{regime}: global reconstruction error "
                f"{reconstruction_error}"
            )

        n_paths = int(
            (component_df["component_type"] == "path").sum()
        )

        n_cycles = int(
            (component_df["component_type"] == "cycle").sum()
        )

        global_paths += n_paths
        global_cycles += n_cycles

        provenance["regimes"][regime] = {
            "sparse_flow_sha256":
                EXPECTED_SPARSE_HASHES[regime],

            "metadata_sha256":
                EXPECTED_METADATA_HASHES[regime],

            "task_realization_audit_sha256":
                EXPECTED_TASK_AUDIT_HASHES[regime],

            "n_tasks":
                int(len(meta)),

            "n_path_components":
                n_paths,

            "n_cycle_components":
                n_cycles,

            "global_reconstruction_max_abs":
                reconstruction_error,

            "max_task_reconstruction_linf_over_volume":
                float(
                    audit_df[
                        "reconstruction_linf_over_volume"
                    ].max()
                ),

            "max_path_B1_residual_over_volume":
                float(
                    audit_df[
                        "path_B1_residual_over_volume"
                    ].max()
                ),

            "max_cycle_B1_residual_over_volume":
                float(
                    audit_df[
                        "cycle_B1_residual_over_volume"
                    ].max()
                ),

            "max_workflow_signature_reconstruction_over_volume":
                float(
                    audit_df[
                        "workflow_signature_reconstruction_over_volume"
                    ].max()
                ),
        }

        print()
        print("=" * 72)
        print(regime.upper())
        print("=" * 72)

        print("tasks:", len(meta))
        print("path components:", n_paths)
        print("cycle components:", n_cycles)

        print(
            "component rows:",
            len(component_df),
        )

        print(
            "global reconstruction max abs:",
            f"{reconstruction_error:.8e}",
        )

        print(
            "max task reconstruction Linf/V:",
            f"{audit_df['reconstruction_linf_over_volume'].max():.8e}",
        )

        print(
            "max workflow reconstruction/V:",
            f"{audit_df['workflow_signature_reconstruction_over_volume'].max():.8e}",
        )

    provenance["total_path_components"] = global_paths
    provenance["total_cycle_components"] = global_cycles

    (OUTPUT_ROOT / "PROVENANCE.json").write_text(
        json.dumps(
            provenance,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=== ROUTE MATERIALIZATION COMPLETE ===")
    print("total paths:", global_paths)
    print("total cycles:", global_cycles)
    print("total components:", global_paths + global_cycles)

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

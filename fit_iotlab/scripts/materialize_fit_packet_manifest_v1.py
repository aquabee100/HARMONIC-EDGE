from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd






PACKET_FREEZE = Path(
    "results/FIT_WIRELESS_PATH_VALIDATION/design/"
    "PACKETIZATION_WIRE_FORMAT_FREEZE.txt"
)

EXPECTED_PACKET_FREEZE_SHA256 = (
    "2128bb6a134bae302590702295e9f485323d799047f6779a21bf0c85fcf00c10"
)

ROUTES_ROOT = Path(
    "results/FIT_WIRELESS_PATH_VALIDATION/results/"
    "decomposed_routes_1e3"
)

ROUTE_PROVENANCE = (
    ROUTES_ROOT / "PROVENANCE.json"
)

EXPECTED_ROUTE_PROVENANCE_SHA256 = (
    "c9b8bc65bb3a2314e8ba7a54029f29c17ae3d636e459f70ab41ccc9e33a89970"
)

SPARSE_ROOT = Path(
    "results/FIT_WIRELESS_PATH_VALIDATION/results/"
    "sparse_realization_1e3"
)

DIRECTED_CALIBRATION = Path(
    "results/FIT_V2_FROZEN/"
    "network_calibration_directed.csv"
)

EXPECTED_DIRECTED_CALIBRATION_SHA256 = (
    "d73d673e3fc9ecbcf504e3a3e6193abf5e7fdb96a36533321724d45ac7b51ffa"
)

OUTPUT_ROOT = Path(
    "results/FIT_WIRELESS_PATH_VALIDATION/results/"
    "packet_manifest_v1"
)


EXPECTED_COMPONENT_HASHES = {
    "nominal":
        "a3df49b80196b89f3332a6c2c9b10d944aae7f4d92c1b0383cccc6cf51b81264",
    "tight":
        "eb0aacaa54adbf875bc810e53c5a310047efc49bb0065cdb7a63a9e16dfe852f",
    "very_tight":
        "e842514f5d8cdb58dd115ad27dd277d76dd15fde40861ecfe3104d956056128f",
}

EXPECTED_VECTOR_HASHES = {
    "nominal":
        "4f6cc5641a769f3b0ea0205596458170ecfa66cba13141700a156d52684817b4",
    "tight":
        "9850d06d03163db93b132373badf9f7c443d0069c65dc95ec5cf59e985739f04",
    "very_tight":
        "277622d4cf14cc5f396a171889df05221be246d52a91af5c9ccb8fee635a5f15",
}

EXPECTED_METADATA_HASHES = {
    "nominal":
        "1d6259fdb95cb6d8fe19650741b8de51a8f94cae570fc736180fec3661554cd7",
    "tight":
        "83be77aa0a2223946e987616171476f90076f563481b09c4132eac26e09492af",
    "very_tight":
        "4f595c62300f18dc9fe7c03a0e34ba686f2fcbdd188446cc071a0c68b3bf3403",
}

EXPECTED_SPARSE_HASHES = {
    "nominal":
        "92ca725738a19c1d5d61c5def23247cbea21a4765b152206cde8e42005da177f",
    "tight":
        "5069cce40f4832164bf5a0d03550dc679a442969df0a68884b8dbaf78b54b3b3",
    "very_tight":
        "8ade9fc7f0dca86da6a6e059f1d170aaea0d7d7e2d47dad613dd7f020fab6888",
}


EXPECTED_COUNTS = {
    "nominal": {
        "components": 166,
        "paths": 162,
        "cycles": 4,
        "frames": 2654,
        "hop_transmissions": 4151,
        "max_packets_component": 68,
    },
    "tight": {
        "components": 154,
        "paths": 154,
        "cycles": 0,
        "frames": 3354,
        "hop_transmissions": 5261,
        "max_packets_component": 88,
    },
    "very_tight": {
        "components": 162,
        "paths": 162,
        "cycles": 0,
        "frames": 4168,
        "hop_transmissions": 6555,
        "max_packets_component": 108,
    },
}

EXPECTED_GLOBAL = {
    "tasks": 90,
    "components": 482,
    "paths": 478,
    "cycles": 4,
    "frames": 10176,
    "hop_transmissions": 15967,
    "max_hops": 4,
    "max_packets_component": 108,
}






BYTES_PER_MB = 1_000_000

FRAME_BYTES = 116
HEADER_BYTES = 28
APP_BYTES_PER_FRAME = 88

CALIBRATION_USEFUL_BYTES_PER_FRAME = 100

MAGIC = 0x4548
PROTOCOL_VERSION = 1

FRAME_TYPE_PATH = 1
FRAME_TYPE_CYCLE = 2

MAX_ROUTE_HOPS = 8
UNUSED_NEXT_HOP = 0xFF

UINT8_MAX = 255
UINT16_MAX = 65535






def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def require_hash(
    path: Path,
    expected: str,
    label: str,
) -> None:
    actual = sha256(path)

    if actual != expected:
        raise RuntimeError(
            f"{label} SHA256 mismatch\n"
            f"expected: {expected}\n"
            f"actual:   {actual}\n"
            f"path:     {path}"
        )


def parse_component_id(
    text: str,
    component_type: str,
) -> int:
    text = str(text)

    prefix = (
        "P"
        if component_type == "path"
        else "C"
    )

    if not text.startswith(prefix):
        raise RuntimeError(
            f"invalid component id/type pair: "
            f"{text} / {component_type}"
        )

    value = int(text[1:])

    if not (0 <= value <= UINT8_MAX):
        raise RuntimeError(
            f"component id out of uint8 range: {text}"
        )

    return value


def apportion_path_bytes(
    coefficients_mb: np.ndarray,
    task_bytes: int,
    component_rows: np.ndarray,
):
    ideal = (
        np.asarray(
            coefficients_mb,
            dtype=np.float64,
        )
        * BYTES_PER_MB
    )

    allocation = np.floor(
        ideal
    ).astype(np.int64)

    fraction = (
        ideal - allocation
    )

    remaining = (
        int(task_bytes)
        - int(allocation.sum())
    )

    if remaining > 0:
        order = sorted(
            range(len(allocation)),
            key=lambda j: (
                -float(fraction[j]),
                int(component_rows[j]),
            ),
        )

        if remaining > len(order):
            raise RuntimeError(
                "largest-remainder allocation requires "
                f"{remaining} additions over only "
                f"{len(order)} components"
            )

        for j in order[:remaining]:
            allocation[j] += 1

    elif remaining < 0:
        need = -remaining

        order = sorted(
            (
                j
                for j in range(len(allocation))
                if allocation[j] > 0
            ),
            key=lambda j: (
                float(fraction[j]),
                int(component_rows[j]),
            ),
        )

        if need > len(order):
            raise RuntimeError(
                "negative floating-point correction "
                "cannot be resolved"
            )

        for j in order[:need]:
            allocation[j] -= 1

    if int(allocation.sum()) != int(task_bytes):
        raise RuntimeError(
            "path allocation does not equal task bytes"
        )

    return allocation, ideal


def packet_count_for_bytes(
    allocated_bytes: int,
) -> int:
    if allocated_bytes <= 0:
        return 0

    return int(
        math.ceil(
            allocated_bytes
            / APP_BYTES_PER_FRAME
        )
    )






def main() -> None:

    if OUTPUT_ROOT.exists():
        existing = [
            p
            for p in OUTPUT_ROOT.rglob("*")
            if p.is_file()
        ]

        if existing:
            raise RuntimeError(
                f"output root is not empty: {OUTPUT_ROOT}"
            )





    require_hash(
        PACKET_FREEZE,
        EXPECTED_PACKET_FREEZE_SHA256,
        "packetization/wire freeze",
    )

    require_hash(
        ROUTE_PROVENANCE,
        EXPECTED_ROUTE_PROVENANCE_SHA256,
        "route provenance",
    )

    require_hash(
        DIRECTED_CALIBRATION,
        EXPECTED_DIRECTED_CALIBRATION_SHA256,
        "directed calibration",
    )

    for regime in (
        "nominal",
        "tight",
        "very_tight",
    ):
        require_hash(
            ROUTES_ROOT
            / regime
            / "components.csv",
            EXPECTED_COMPONENT_HASHES[regime],
            f"{regime} components",
        )

        require_hash(
            ROUTES_ROOT
            / regime
            / "component_edge_vectors.npy",
            EXPECTED_VECTOR_HASHES[regime],
            f"{regime} component vectors",
        )

        require_hash(
            SPARSE_ROOT
            / regime
            / "flow_metadata.csv",
            EXPECTED_METADATA_HASHES[regime],
            f"{regime} sparse metadata",
        )

        require_hash(
            SPARSE_ROOT
            / regime
            / "sparse_flows_1e3.npy",
            EXPECTED_SPARSE_HASHES[regime],
            f"{regime} sparse flows",
        )











    calibration = pd.read_csv(
        DIRECTED_CALIBRATION
    )

    if len(calibration) != 49:
        raise RuntimeError(
            f"expected 49 directed calibration rows, "
            f"got {len(calibration)}"
        )

    calibration["g100_effective_mbps"] = (
        calibration[
            "throughput_mbps"
        ].astype(float)
        * calibration[
            "pdr"
        ].astype(float)
    )

    directed_keys = [
        (
            int(r.u),
            int(r.v),
        )
        for _, r in calibration.iterrows()
    ]

    if len(set(directed_keys)) != len(directed_keys):
        raise RuntimeError(
            "directed calibration contains duplicate edges"
        )

    g100 = calibration[
        "g100_effective_mbps"
    ].to_numpy(float)


    if not (
        abs(np.mean(g100) - 0.130407) < 1e-6
        and abs(np.median(g100) - 0.132026) < 1e-6
        and abs(np.min(g100) - 0.111488) < 1e-6
        and abs(np.max(g100) - 0.133932) < 1e-6
    ):
        raise RuntimeError(
            "effective directed calibration does not "
            "reproduce frozen useful-goodput statistics"
        )

    calibration_lookup = {}

    for _, r in calibration.iterrows():
        key = (
            int(r.u),
            int(r.v),
        )

        calibration_lookup[key] = {
            "throughput_mbps":
                float(r.throughput_mbps),

            "pdr":
                float(r.pdr),

            "g100_effective_mbps":
                float(r.g100_effective_mbps),

            "rssi_dbm":
                float(r.rssi_dbm),
        }





    component_rows_out = []
    packet_rows_out = []
    hop_rows_out = []
    task_audit_rows = []

    global_component_row = 0
    global_packet_row = 0
    global_hop_row = 0

    regime_summaries = {}





    for regime in (
        "nominal",
        "tight",
        "very_tight",
    ):
        components = pd.read_csv(
            ROUTES_ROOT
            / regime
            / "components.csv"
        ).sort_values(
            "component_row"
        ).reset_index(drop=True)

        vectors = np.load(
            ROUTES_ROOT
            / regime
            / "component_edge_vectors.npy",
            allow_pickle=False,
        )

        metadata = pd.read_csv(
            SPARSE_ROOT
            / regime
            / "flow_metadata.csv"
        ).sort_values(
            "row_index"
        ).reset_index(drop=True)

        sparse = np.load(
            SPARSE_ROOT
            / regime
            / "sparse_flows_1e3.npy",
            allow_pickle=False,
        )

        if len(components) != len(vectors):
            raise RuntimeError(
                f"{regime}: component/vector row mismatch"
            )

        if len(metadata) != len(sparse):
            raise RuntimeError(
                f"{regime}: metadata/sparse row mismatch"
            )

        expected_component_rows = np.arange(
            len(components),
            dtype=int,
        )

        actual_component_rows = components[
            "component_row"
        ].astype(int).to_numpy()

        if not np.array_equal(
            actual_component_rows,
            expected_component_rows,
        ):
            raise RuntimeError(
                f"{regime}: component_row is not contiguous"
            )

        allocations = np.zeros(
            len(components),
            dtype=np.int64,
        )

        ideal_bytes = np.zeros(
            len(components),
            dtype=np.float64,
        )





        for task_row in range(len(metadata)):
            task_components = components[
                components[
                    "task_row"
                ].astype(int)
                == task_row
            ]

            path_components = task_components[
                task_components[
                    "component_type"
                ]
                == "path"
            ]

            cycle_components = task_components[
                task_components[
                    "component_type"
                ]
                == "cycle"
            ]

            if len(path_components) == 0:
                raise RuntimeError(
                    f"{regime} task row {task_row}: "
                    "no source-to-server path components"
                )

            task_mb = float(
                metadata.loc[
                    task_row,
                    "data_volume_mb",
                ]
            )

            task_bytes = int(
                round(
                    task_mb
                    * BYTES_PER_MB
                )
            )

            path_indices = (
                path_components.index
                .to_numpy(dtype=int)
            )

            path_alloc, path_ideal = (
                apportion_path_bytes(
                    path_components[
                        "coefficient_mb"
                    ].to_numpy(float),
                    task_bytes,
                    path_components[
                        "component_row"
                    ].to_numpy(int),
                )
            )

            allocations[
                path_indices
            ] = path_alloc

            ideal_bytes[
                path_indices
            ] = path_ideal

            if int(
                allocations[
                    path_indices
                ].sum()
            ) != task_bytes:
                raise RuntimeError(
                    f"{regime} task row {task_row}: "
                    "path bytes do not equal task bytes"
                )





            if len(cycle_components):
                cycle_indices = (
                    cycle_components.index
                    .to_numpy(dtype=int)
                )

                cycle_ideal = (
                    cycle_components[
                        "coefficient_mb"
                    ].to_numpy(float)
                    * BYTES_PER_MB
                )

                cycle_alloc = np.asarray(
                    [
                        int(
                            math.floor(
                                float(x) + 0.5
                            )
                        )
                        for x in cycle_ideal
                    ],
                    dtype=np.int64,
                )

                allocations[
                    cycle_indices
                ] = cycle_alloc

                ideal_bytes[
                    cycle_indices
                ] = cycle_ideal

        if np.any(allocations <= 0):
            bad = np.where(
                allocations <= 0
            )[0].tolist()

            raise RuntimeError(
                f"{regime}: zero/non-positive "
                f"component allocations: {bad}"
            )





        regime_edge_linf = []
        regime_edge_rel_l1 = []

        for task_row in range(len(metadata)):
            task_components = components[
                components[
                    "task_row"
                ].astype(int)
                == task_row
            ]

            task_indices = (
                task_components.index
                .to_numpy(dtype=int)
            )

            path_indices = (
                task_components[
                    task_components[
                        "component_type"
                    ]
                    == "path"
                ].index.to_numpy(
                    dtype=int
                )
            )

            cycle_indices = (
                task_components[
                    task_components[
                        "component_type"
                    ]
                    == "cycle"
                ].index.to_numpy(
                    dtype=int
                )
            )

            task_mb = float(
                metadata.loc[
                    task_row,
                    "data_volume_mb",
                ]
            )

            task_bytes = int(
                round(
                    task_mb
                    * BYTES_PER_MB
                )
            )

            reconstructed_byte_edge = np.zeros(
                sparse.shape[1],
                dtype=np.float64,
            )

            for idx in task_indices:
                vec = np.asarray(
                    vectors[idx],
                    dtype=np.float64,
                )

                active = (
                    np.abs(vec) > 1e-15
                )

                reconstructed_byte_edge[
                    active
                ] += (
                    np.sign(
                        vec[active]
                    )
                    * float(
                        allocations[idx]
                    )
                )

            ideal_byte_edge = (
                np.asarray(
                    sparse[task_row],
                    dtype=np.float64,
                )
                * BYTES_PER_MB
            )

            edge_error = (
                reconstructed_byte_edge
                - ideal_byte_edge
            )

            edge_linf = float(
                np.max(
                    np.abs(
                        edge_error
                    )
                )
            )

            edge_rel_l1 = float(
                np.sum(
                    np.abs(
                        edge_error
                    )
                )
                / max(
                    np.sum(
                        np.abs(
                            ideal_byte_edge
                        )
                    ),
                    1e-15,
                )
            )

            regime_edge_linf.append(
                edge_linf
            )

            regime_edge_rel_l1.append(
                edge_rel_l1
            )

            path_bytes = int(
                allocations[
                    path_indices
                ].sum()
            )

            cycle_bytes = int(
                allocations[
                    cycle_indices
                ].sum()
            ) if len(cycle_indices) else 0

            task_frames = 0
            task_hop_tx = 0

            for idx in task_indices:
                count = packet_count_for_bytes(
                    int(
                        allocations[idx]
                    )
                )

                task_frames += count

                task_hop_tx += (
                    count
                    * int(
                        components.loc[
                            idx,
                            "hop_count",
                        ]
                    )
                )

            task_audit_rows.append(
                {
                    "regime":
                        regime,

                    "task_row":
                        task_row,

                    "task_id":
                        int(
                            metadata.loc[
                                task_row,
                                "task_id",
                            ]
                        ),

                    "workflow_id":
                        int(
                            metadata.loc[
                                task_row,
                                "workflow_id",
                            ]
                        ),

                    "task_data_volume_mb":
                        task_mb,

                    "task_bytes":
                        task_bytes,

                    "path_allocated_bytes":
                        path_bytes,

                    "cycle_allocated_bytes":
                        cycle_bytes,

                    "component_allocated_bytes":
                        path_bytes
                        + cycle_bytes,

                    "component_frames":
                        task_frames,

                    "planned_hop_transmissions":
                        task_hop_tx,

                    "integer_edge_linf_error_bytes":
                        edge_linf,

                    "integer_edge_relative_l1_error":
                        edge_rel_l1,
                }
            )

            if path_bytes != task_bytes:
                raise RuntimeError(
                    f"{regime} task {task_row}: "
                    "task path-volume identity failed"
                )





        regime_packet_start = (
            global_packet_row
        )

        regime_hop_start = (
            global_hop_row
        )

        regime_path_frames = 0
        regime_cycle_frames = 0

        regime_components_start = (
            global_component_row
        )

        used_route_hops = set()

        for idx, row in components.iterrows():
            component_type = str(
                row["component_type"]
            )

            if component_type == "path":
                frame_type = (
                    FRAME_TYPE_PATH
                )
            elif component_type == "cycle":
                frame_type = (
                    FRAME_TYPE_CYCLE
                )
            else:
                raise RuntimeError(
                    f"{regime}: unknown component type "
                    f"{component_type}"
                )

            component_id_text = str(
                row["component_id"]
            )

            component_id = (
                parse_component_id(
                    component_id_text,
                    component_type,
                )
            )

            task_id = int(
                row["task_id"]
            )

            workflow_id = int(
                row["workflow_id"]
            )

            if not (
                0 <= task_id <= UINT16_MAX
            ):
                raise RuntimeError(
                    f"task_id out of uint16 range: "
                    f"{task_id}"
                )

            physical_nodes = [
                int(x)
                for x in json.loads(
                    row["physical_nodes"]
                )
            ]

            model_nodes = [
                int(x)
                for x in json.loads(
                    row["model_nodes"]
                )
            ]

            edge_indices = [
                int(x)
                for x in json.loads(
                    row["edge_indices"]
                )
            ]

            hop_count = int(
                row["hop_count"]
            )

            if hop_count != len(
                physical_nodes
            ) - 1:
                raise RuntimeError(
                    f"{regime} component {idx}: "
                    "physical route length mismatch"
                )

            if hop_count != len(
                edge_indices
            ):
                raise RuntimeError(
                    f"{regime} component {idx}: "
                    "edge-count mismatch"
                )

            if not (
                1 <= hop_count
                <= MAX_ROUTE_HOPS
            ):
                raise RuntimeError(
                    f"{regime} component {idx}: "
                    f"invalid hop_count={hop_count}"
                )

            route_start = int(
                physical_nodes[0]
            )

            route_end = int(
                physical_nodes[-1]
            )

            if not (
                0 <= route_start <= UINT8_MAX
                and
                0 <= route_end <= UINT8_MAX
            ):
                raise RuntimeError(
                    "physical node id exceeds uint8"
                )

            if component_type == "path":
                if route_start != int(
                    row[
                        "source_physical"
                    ]
                ):
                    raise RuntimeError(
                        f"{regime} component {idx}: "
                        "path start mismatch"
                    )

                if route_end != int(
                    row[
                        "server_physical"
                    ]
                ):
                    raise RuntimeError(
                        f"{regime} component {idx}: "
                        "path end mismatch"
                    )

            else:
                if route_start != route_end:
                    raise RuntimeError(
                        f"{regime} component {idx}: "
                        "cycle route is not closed"
                    )

            next_hops = (
                physical_nodes[1:]
                + [
                    UNUSED_NEXT_HOP
                ]
                * (
                    MAX_ROUTE_HOPS
                    - hop_count
                )
            )

            if len(next_hops) != MAX_ROUTE_HOPS:
                raise RuntimeError(
                    "next-hop array width mismatch"
                )

            if (
                next_hops[
                    hop_count - 1
                ]
                != route_end
            ):
                raise RuntimeError(
                    "route_end / last next-hop mismatch"
                )

            if any(
                x != UNUSED_NEXT_HOP
                for x in next_hops[
                    hop_count:
                ]
            ):
                raise RuntimeError(
                    "unused next-hop slots not 0xff"
                )

            allocated = int(
                allocations[idx]
            )

            ideal = float(
                ideal_bytes[idx]
            )

            packet_count = (
                packet_count_for_bytes(
                    allocated
                )
            )

            if not (
                1 <= packet_count
                <= UINT16_MAX
            ):
                raise RuntimeError(
                    f"{regime} component {idx}: "
                    "packet count outside uint16"
                )



            route_effective_service_s = (
                0.0
            )

            route_raw_service_s = (
                0.0
            )

            route_g100_values = []

            for hop_index, (
                tx_node,
                rx_node,
            ) in enumerate(
                zip(
                    physical_nodes[:-1],
                    physical_nodes[1:],
                )
            ):
                key = (
                    int(tx_node),
                    int(rx_node),
                )

                if key not in (
                    calibration_lookup
                ):
                    raise RuntimeError(
                        f"{regime} component {idx}: "
                        f"missing calibration {key}"
                    )

                cal = (
                    calibration_lookup[
                        key
                    ]
                )

                used_route_hops.add(
                    key
                )

                g_eff = float(
                    cal[
                        "g100_effective_mbps"
                    ]
                )

                g_raw = float(
                    cal[
                        "throughput_mbps"
                    ]
                )

                route_g100_values.append(
                    g_eff
                )

                route_effective_service_s += (
                    CALIBRATION_USEFUL_BYTES_PER_FRAME
                    * 8
                    / (
                        g_eff
                        * 1e6
                    )
                )

                route_raw_service_s += (
                    CALIBRATION_USEFUL_BYTES_PER_FRAME
                    * 8
                    / (
                        g_raw
                        * 1e6
                    )
                )

            global_component = (
                global_component_row
            )

            component_rows_out.append(
                {
                    "global_component_row":
                        global_component,

                    "regime":
                        regime,

                    "regime_component_row":
                        int(
                            row[
                                "component_row"
                            ]
                        ),

                    "batch_id":
                        int(
                            row["batch_id"]
                        ),

                    "task_row":
                        int(
                            row["task_row"]
                        ),

                    "task_id":
                        task_id,

                    "workflow_id":
                        workflow_id,

                    "component_type":
                        component_type,

                    "frame_type":
                        frame_type,

                    "component_id_text":
                        component_id_text,

                    "component_id":
                        component_id,

                    "coefficient_mb":
                        float(
                            row[
                                "coefficient_mb"
                            ]
                        ),

                    "ideal_bytes":
                        ideal,

                    "allocated_bytes":
                        allocated,

                    "rounding_error_bytes":
                        allocated - ideal,

                    "packet_count":
                        packet_count,

                    "hop_count":
                        hop_count,

                    "planned_hop_transmissions":
                        packet_count
                        * hop_count,

                    "route_start":
                        route_start,

                    "route_end":
                        route_end,

                    "edge_indices":
                        json.dumps(
                            edge_indices,
                            separators=(",", ":"),
                        ),

                    "model_nodes":
                        json.dumps(
                            model_nodes,
                            separators=(",", ":"),
                        ),

                    "physical_nodes":
                        json.dumps(
                            physical_nodes,
                            separators=(",", ":"),
                        ),

                    "next_hop_0":
                        next_hops[0],

                    "next_hop_1":
                        next_hops[1],

                    "next_hop_2":
                        next_hops[2],

                    "next_hop_3":
                        next_hops[3],

                    "next_hop_4":
                        next_hops[4],

                    "next_hop_5":
                        next_hops[5],

                    "next_hop_6":
                        next_hops[6],

                    "next_hop_7":
                        next_hops[7],

                    "application_capacity_bytes":
                        packet_count
                        * APP_BYTES_PER_FRAME,

                    "application_padding_bytes":
                        packet_count
                        * APP_BYTES_PER_FRAME
                        - allocated,

                    "header_bytes_total":
                        packet_count
                        * HEADER_BYTES,

                    "radio_payload_bytes_total":
                        packet_count
                        * FRAME_BYTES,

                    "calibration_useful_equivalent_bytes":
                        packet_count
                        * CALIBRATION_USEFUL_BYTES_PER_FRAME,

                    "min_route_g100_effective_mbps":
                        min(
                            route_g100_values
                        ),

                    "max_route_g100_effective_mbps":
                        max(
                            route_g100_values
                        ),

                    "calibration_effective_service_s_per_packet_route":
                        route_effective_service_s,

                    "calibration_raw_service_s_per_packet_route":
                        route_raw_service_s,

                    "calibration_effective_service_s_all_packets":
                        route_effective_service_s
                        * packet_count,
                }
            )

            if component_type == "path":
                regime_path_frames += (
                    packet_count
                )
            else:
                regime_cycle_frames += (
                    packet_count
                )









            for sequence in range(
                packet_count
            ):
                byte_offset = (
                    sequence
                    * APP_BYTES_PER_FRAME
                )

                remaining = (
                    allocated
                    - byte_offset
                )

                useful_len = min(
                    APP_BYTES_PER_FRAME,
                    remaining,
                )

                if not (
                    1 <= useful_len
                    <= APP_BYTES_PER_FRAME
                ):
                    raise RuntimeError(
                        f"{regime} component {idx}: "
                        f"invalid useful_len "
                        f"{useful_len}"
                    )

                packet_row = (
                    global_packet_row
                )

                packet_rows_out.append(
                    {
                        "global_packet_row":
                            packet_row,

                        "regime":
                            regime,

                        "global_component_row":
                            global_component,

                        "regime_component_row":
                            int(
                                row[
                                    "component_row"
                                ]
                            ),

                        "batch_id":
                            int(
                                row[
                                    "batch_id"
                                ]
                            ),

                        "task_row":
                            int(
                                row[
                                    "task_row"
                                ]
                            ),

                        "task_id":
                            task_id,

                        "workflow_id":
                            workflow_id,

                        "component_type":
                            component_type,

                        "frame_type":
                            frame_type,

                        "component_id":
                            component_id,

                        "sequence":
                            sequence,

                        "packet_count":
                            packet_count,

                        "useful_len":
                            useful_len,

                        "component_byte_offset":
                            byte_offset,

                        "magic":
                            MAGIC,

                        "protocol_version":
                            PROTOCOL_VERSION,

                        "session_id_policy":
                            "runtime_orchestrator",

                        "session_id_template":
                            0,

                        "initial_hop_index":
                            0,

                        "hop_count":
                            hop_count,

                        "route_start":
                            route_start,

                        "route_end":
                            route_end,

                        "next_hop_0":
                            next_hops[0],

                        "next_hop_1":
                            next_hops[1],

                        "next_hop_2":
                            next_hops[2],

                        "next_hop_3":
                            next_hops[3],

                        "next_hop_4":
                            next_hops[4],

                        "next_hop_5":
                            next_hops[5],

                        "next_hop_6":
                            next_hops[6],

                        "next_hop_7":
                            next_hops[7],

                        "header_bytes":
                            HEADER_BYTES,

                        "application_capacity_bytes":
                            APP_BYTES_PER_FRAME,

                        "radio_payload_bytes":
                            FRAME_BYTES,

                        "zero_padding_bytes":
                            APP_BYTES_PER_FRAME
                            - useful_len,

                        "calibration_useful_equivalent_bytes":
                            CALIBRATION_USEFUL_BYTES_PER_FRAME,

                        "calibration_effective_service_s_packet_route":
                            route_effective_service_s,
                    }
                )









                for hop_index, (
                    tx_node,
                    rx_node,
                ) in enumerate(
                    zip(
                        physical_nodes[:-1],
                        physical_nodes[1:],
                    )
                ):
                    cal = (
                        calibration_lookup[
                            (
                                int(tx_node),
                                int(rx_node),
                            )
                        ]
                    )

                    raw_rate = float(
                        cal[
                            "throughput_mbps"
                        ]
                    )

                    pdr = float(
                        cal["pdr"]
                    )

                    effective_rate = float(
                        cal[
                            "g100_effective_mbps"
                        ]
                    )

                    g88_large_stream = (
                        effective_rate
                        * APP_BYTES_PER_FRAME
                        / CALIBRATION_USEFUL_BYTES_PER_FRAME
                    )

                    effective_service_s = (
                        CALIBRATION_USEFUL_BYTES_PER_FRAME
                        * 8
                        / (
                            effective_rate
                            * 1e6
                        )
                    )

                    raw_service_s = (
                        CALIBRATION_USEFUL_BYTES_PER_FRAME
                        * 8
                        / (
                            raw_rate
                            * 1e6
                        )
                    )

                    hop_rows_out.append(
                        {
                            "global_hop_row":
                                global_hop_row,

                            "global_packet_row":
                                packet_row,

                            "regime":
                                regime,

                            "global_component_row":
                                global_component,

                            "regime_component_row":
                                int(
                                    row[
                                        "component_row"
                                    ]
                                ),

                            "task_id":
                                task_id,

                            "frame_type":
                                frame_type,

                            "component_id":
                                component_id,

                            "sequence":
                                sequence,

                            "packet_count":
                                packet_count,

                            "hop_index":
                                hop_index,

                            "hop_count":
                                hop_count,

                            "tx_physical":
                                int(
                                    tx_node
                                ),

                            "rx_physical":
                                int(
                                    rx_node
                                ),

                            "useful_len":
                                useful_len,

                            "radio_payload_bytes":
                                FRAME_BYTES,

                            "calibration_useful_equivalent_bytes":
                                CALIBRATION_USEFUL_BYTES_PER_FRAME,

                            "directed_raw_throughput_mbps":
                                raw_rate,

                            "directed_topology_pdr":
                                pdr,

                            "directed_g100_effective_mbps":
                                effective_rate,

                            "directed_g88_large_stream_mbps":
                                g88_large_stream,

                            "calibration_effective_service_s":
                                effective_service_s,

                            "calibration_raw_service_s":
                                raw_service_s,

                            "rssi_dbm":
                                float(
                                    cal[
                                        "rssi_dbm"
                                    ]
                                ),

                            "planned_only":
                                1,
                        }
                    )

                    global_hop_row += 1

                global_packet_row += 1

            global_component_row += 1





        regime_component_end = (
            global_component_row
        )

        regime_packet_end = (
            global_packet_row
        )

        regime_hop_end = (
            global_hop_row
        )

        n_components = (
            regime_component_end
            - regime_components_start
        )

        n_frames = (
            regime_packet_end
            - regime_packet_start
        )

        n_hop_tx = (
            regime_hop_end
            - regime_hop_start
        )

        n_paths = int(
            (
                components[
                    "component_type"
                ]
                == "path"
            ).sum()
        )

        n_cycles = int(
            (
                components[
                    "component_type"
                ]
                == "cycle"
            ).sum()
        )

        packet_counts = np.asarray(
            [
                packet_count_for_bytes(
                    int(x)
                )
                for x in allocations
            ],
            dtype=int,
        )

        max_packets_component = int(
            packet_counts.max()
        )

        expected = (
            EXPECTED_COUNTS[
                regime
            ]
        )

        observed = {
            "components":
                n_components,

            "paths":
                n_paths,

            "cycles":
                n_cycles,

            "frames":
                n_frames,

            "hop_transmissions":
                n_hop_tx,

            "max_packets_component":
                max_packets_component,
        }

        for key, expected_value in (
            expected.items()
        ):
            if observed[key] != expected_value:
                raise RuntimeError(
                    f"{regime}: {key} mismatch: "
                    f"observed={observed[key]}, "
                    f"expected={expected_value}"
                )

        regime_application_bytes = int(
            allocations.sum()
        )

        regime_radio_payload_bytes = (
            n_frames
            * FRAME_BYTES
        )

        regime_calibration_equivalent_bytes = (
            n_frames
            * CALIBRATION_USEFUL_BYTES_PER_FRAME
        )

        regime_padding_bytes = (
            n_frames
            * APP_BYTES_PER_FRAME
            - regime_application_bytes
        )

        regime_summaries[
            regime
        ] = {
            **observed,

            "path_frames":
                regime_path_frames,

            "cycle_frames":
                regime_cycle_frames,

            "application_bytes":
                regime_application_bytes,

            "radio_payload_bytes":
                regime_radio_payload_bytes,

            "calibration_useful_equivalent_bytes":
                regime_calibration_equivalent_bytes,

            "application_padding_bytes":
                regime_padding_bytes,

            "max_integer_edge_linf_error_bytes":
                float(
                    max(
                        regime_edge_linf
                    )
                ),

            "median_integer_edge_relative_l1_error":
                float(
                    np.median(
                        regime_edge_rel_l1
                    )
                ),

            "max_integer_edge_relative_l1_error":
                float(
                    max(
                        regime_edge_rel_l1
                    )
                ),

            "unique_directed_route_hops":
                int(
                    len(
                        used_route_hops
                    )
                ),
        }

        print()
        print("=" * 78)
        print(regime.upper())
        print("=" * 78)

        print(
            "components:",
            n_components,
        )

        print(
            "path/cycle components:",
            n_paths,
            n_cycles,
        )

        print(
            "component frames:",
            n_frames,
        )

        print(
            "path/cycle frames:",
            regime_path_frames,
            regime_cycle_frames,
        )

        print(
            "planned hop transmissions:",
            n_hop_tx,
        )

        print(
            "max packets/component:",
            max_packets_component,
        )

        print(
            "application bytes:",
            regime_application_bytes,
        )

        print(
            "radio payload bytes:",
            regime_radio_payload_bytes,
        )

        print(
            "application padding bytes:",
            regime_padding_bytes,
        )

        print(
            "max integer edge Linf error:",
            f"{max(regime_edge_linf):.8f}",
            "bytes",
        )

        print(
            "max integer edge relative L1:",
            f"{max(regime_edge_rel_l1):.8e}",
        )





    component_df = pd.DataFrame(
        component_rows_out
    )

    packet_df = pd.DataFrame(
        packet_rows_out
    )

    hop_df = pd.DataFrame(
        hop_rows_out
    )

    task_audit_df = pd.DataFrame(
        task_audit_rows
    )

    n_tasks = len(
        task_audit_df
    )

    n_components = len(
        component_df
    )

    n_paths = int(
        (
            component_df[
                "component_type"
            ]
            == "path"
        ).sum()
    )

    n_cycles = int(
        (
            component_df[
                "component_type"
            ]
            == "cycle"
        ).sum()
    )

    n_frames = len(
        packet_df
    )

    n_hop_tx = len(
        hop_df
    )

    max_hops = int(
        component_df[
            "hop_count"
        ].max()
    )

    max_packets_component = int(
        component_df[
            "packet_count"
        ].max()
    )

    global_observed = {
        "tasks":
            n_tasks,

        "components":
            n_components,

        "paths":
            n_paths,

        "cycles":
            n_cycles,

        "frames":
            n_frames,

        "hop_transmissions":
            n_hop_tx,

        "max_hops":
            max_hops,

        "max_packets_component":
            max_packets_component,
    }

    for key, expected_value in (
        EXPECTED_GLOBAL.items()
    ):
        if (
            global_observed[key]
            != expected_value
        ):
            raise RuntimeError(
                f"global {key} mismatch: "
                f"observed={global_observed[key]}, "
                f"expected={expected_value}"
            )

    if not np.array_equal(
        packet_df[
            "global_packet_row"
        ].to_numpy(int),
        np.arange(
            len(packet_df),
            dtype=int,
        ),
    ):
        raise RuntimeError(
            "global packet rows are not contiguous"
        )

    if not np.array_equal(
        hop_df[
            "global_hop_row"
        ].to_numpy(int),
        np.arange(
            len(hop_df),
            dtype=int,
        ),
    ):
        raise RuntimeError(
            "global hop rows are not contiguous"
        )

    path_application_bytes = int(
        component_df.loc[
            component_df[
                "component_type"
            ]
            == "path",
            "allocated_bytes",
        ].sum()
    )

    cycle_application_bytes = int(
        component_df.loc[
            component_df[
                "component_type"
            ]
            == "cycle",
            "allocated_bytes",
        ].sum()
    )

    total_application_bytes = (
        path_application_bytes
        + cycle_application_bytes
    )

    path_frames = int(
        component_df.loc[
            component_df[
                "component_type"
            ]
            == "path",
            "packet_count",
        ].sum()
    )

    cycle_frames = int(
        component_df.loc[
            component_df[
                "component_type"
            ]
            == "cycle",
            "packet_count",
        ].sum()
    )

    if path_application_bytes != 873000:
        raise RuntimeError(
            "global source-to-server application "
            f"bytes mismatch: {path_application_bytes}"
        )

    if cycle_application_bytes != 42:
        raise RuntimeError(
            "global cycle bytes mismatch: "
            f"{cycle_application_bytes}"
        )

    if path_frames + cycle_frames != n_frames:
        raise RuntimeError(
            "path/cycle frame partition mismatch"
        )

    total_radio_payload_bytes = (
        n_frames
        * FRAME_BYTES
    )

    total_application_capacity_bytes = (
        n_frames
        * APP_BYTES_PER_FRAME
    )

    total_padding_bytes = (
        total_application_capacity_bytes
        - total_application_bytes
    )

    total_header_bytes = (
        n_frames
        * HEADER_BYTES
    )

    total_calibration_equivalent_bytes = (
        n_frames
        * CALIBRATION_USEFUL_BYTES_PER_FRAME
    )




    total_calibration_effective_service_s = float(
        hop_df[
            "calibration_effective_service_s"
        ].sum()
    )

    print()
    print("=" * 78)
    print("GLOBAL")
    print("=" * 78)

    print(
        "tasks:",
        n_tasks,
    )

    print(
        "components:",
        n_components,
    )

    print(
        "paths/cycles:",
        n_paths,
        n_cycles,
    )

    print(
        "component frames:",
        n_frames,
    )

    print(
        "path/cycle frames:",
        path_frames,
        cycle_frames,
    )

    print(
        "planned hop transmissions:",
        n_hop_tx,
    )

    print(
        "path application bytes:",
        path_application_bytes,
    )

    print(
        "cycle application bytes:",
        cycle_application_bytes,
    )

    print(
        "total application bytes:",
        total_application_bytes,
    )

    print(
        "total application padding bytes:",
        total_padding_bytes,
    )

    print(
        "total header bytes:",
        total_header_bytes,
    )

    print(
        "total radio payload bytes:",
        total_radio_payload_bytes,
    )

    print(
        "calibration useful-equivalent bytes:",
        total_calibration_equivalent_bytes,
    )

    print(
        "max hops:",
        max_hops,
    )

    print(
        "max packets/component:",
        max_packets_component,
    )

    print(
        "planned calibration-effective "
        "serial hop-service sum [s]:",
        f"{total_calibration_effective_service_s:.9f}",
    )





    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact_paths = {
        "component_packetization.csv":
            OUTPUT_ROOT
            / "component_packetization.csv",

        "packet_manifest.csv":
            OUTPUT_ROOT
            / "packet_manifest.csv",

        "hop_service_manifest.csv":
            OUTPUT_ROOT
            / "hop_service_manifest.csv",

        "task_packetization_audit.csv":
            OUTPUT_ROOT
            / "task_packetization_audit.csv",
    }

    component_df.to_csv(
        artifact_paths[
            "component_packetization.csv"
        ],
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    )

    packet_df.to_csv(
        artifact_paths[
            "packet_manifest.csv"
        ],
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    )

    hop_df.to_csv(
        artifact_paths[
            "hop_service_manifest.csv"
        ],
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    )

    task_audit_df.to_csv(
        artifact_paths[
            "task_packetization_audit.csv"
        ],
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    )

    output_hashes = {
        name:
            sha256(path)
        for name, path in (
            artifact_paths.items()
        )
    }

    provenance = {
        "status":
            "MATERIALIZED_BEFORE_FORWARDING_FIRMWARE_IMPLEMENTATION",

        "script":
            str(
                Path(__file__)
            ),

        "script_sha256":
            sha256(
                Path(__file__)
            ),

        "python_version":
            platform.python_version(),

        "numpy_version":
            np.__version__,

        "pandas_version":
            pd.__version__,

        "packetization_wire_freeze": {
            "path":
                str(
                    PACKET_FREEZE
                ),

            "sha256":
                EXPECTED_PACKET_FREEZE_SHA256,
        },

        "route_provenance": {
            "path":
                str(
                    ROUTE_PROVENANCE
                ),

            "sha256":
                EXPECTED_ROUTE_PROVENANCE_SHA256,
        },

        "directed_calibration": {
            "path":
                str(
                    DIRECTED_CALIBRATION
                ),

            "sha256":
                EXPECTED_DIRECTED_CALIBRATION_SHA256,

            "g100_definition":
                "throughput_mbps * pdr",

            "pdr_reapplied_after_g100":
                False,

            "effective_g100_stats_mbps": {
                "mean":
                    float(
                        np.mean(
                            g100
                        )
                    ),

                "median":
                    float(
                        np.median(
                            g100
                        )
                    ),

                "min":
                    float(
                        np.min(
                            g100
                        )
                    ),

                "max":
                    float(
                        np.max(
                            g100
                        )
                    ),
            },
        },

        "frame_format": {
            "gnrc_payload_bytes":
                FRAME_BYTES,

            "header_bytes":
                HEADER_BYTES,

            "application_capacity_bytes":
                APP_BYTES_PER_FRAME,

            "calibration_useful_bytes_per_frame":
                CALIBRATION_USEFUL_BYTES_PER_FRAME,

            "magic":
                MAGIC,

            "protocol_version":
                PROTOCOL_VERSION,

            "max_route_hops":
                MAX_ROUTE_HOPS,

            "session_id":
                "runtime_orchestrator",

            "crc":
                "runtime_after_serialization",
        },

        "packet_manifest_semantics": {
            "rows":
                "source-initiated component frames",

            "relay_frames":
                "not duplicated as packet rows",

            "hop_service_rows":
                (
                    "planned hop transmissions conditional "
                    "on successful arrival at each predecessor"
                ),

            "planned_hop_count_is_not_observed_tx_count":
                True,

            "calibration_service_is_not_measured_wall_clock":
                True,
        },

        "regimes":
            regime_summaries,

        "global": {
            **global_observed,

            "path_frames":
                path_frames,

            "cycle_frames":
                cycle_frames,

            "path_application_bytes":
                path_application_bytes,

            "cycle_application_bytes":
                cycle_application_bytes,

            "total_application_bytes":
                total_application_bytes,

            "total_application_capacity_bytes":
                total_application_capacity_bytes,

            "total_application_padding_bytes":
                total_padding_bytes,

            "total_header_bytes":
                total_header_bytes,

            "total_radio_payload_bytes":
                total_radio_payload_bytes,

            "total_calibration_useful_equivalent_bytes":
                total_calibration_equivalent_bytes,

            "planned_calibration_effective_serial_hop_service_sum_s":
                total_calibration_effective_service_s,
        },

        "input_sha256": {
            "components":
                EXPECTED_COMPONENT_HASHES,

            "component_edge_vectors":
                EXPECTED_VECTOR_HASHES,

            "sparse_metadata":
                EXPECTED_METADATA_HASHES,

            "sparse_flows":
                EXPECTED_SPARSE_HASHES,
        },

        "output_sha256":
            output_hashes,
    }

    provenance_path = (
        OUTPUT_ROOT
        / "PROVENANCE.json"
    )

    provenance_path.write_text(
        json.dumps(
            provenance,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=== PACKET MANIFEST MATERIALIZATION COMPLETE ===")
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

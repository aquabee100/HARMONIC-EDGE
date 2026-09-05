from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .manifest import validate_manifest


def _edge_key(u: int, v: int) -> tuple[int, int]:
    return tuple(sorted((int(u), int(v))))


def build_measured_plant(
    manifest: dict,
    link_csv: str | Path,
    server_csv: str | Path,
    *,
    r7_root: str | Path | None = None,
):
    """
    Build the existing R7 Plant directly from testbed measurements.

    Link CSV required:
      u,v,throughput_mbps,pdr

    Optional:
      rtt_ms,rssi_dbm,lqi

    Effective model capacity:
      C_e = throughput_mbps/8 * pdr   [MB/s]

    Server CSV required:
      node_id,compute_units_per_s,capacity_units

    The workload generator/executor must use the same compute-unit definition.
    """
    validate_manifest(manifest)

    if r7_root is not None:
        import sys
        src = Path(r7_root) / "source"
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))

    from harmonic_coop.cell_complex import complex_from_graph
    from harmonic_coop.scenario import Plant

    links = pd.read_csv(link_csv)
    servers_df = pd.read_csv(server_csv)

    for c in ("u", "v", "throughput_mbps", "pdr"):
        if c not in links:
            raise ValueError(f"link CSV missing {c}")
    for c in ("node_id", "compute_units_per_s", "capacity_units"):
        if c not in servers_df:
            raise ValueError(f"server CSV missing {c}")

    link_map = {}
    for r in links.itertuples(index=False):
        pdr = float(np.clip(float(r.pdr), 0.0, 1.0))
        mbps = max(float(r.throughput_mbps), 1e-9)
        link_map[_edge_key(r.u, r.v)] = (mbps / 8.0) * max(pdr, 1e-4)

    edges = [tuple(map(int, e)) for e in manifest["edges"]]
    capacities = []
    missing = []
    for u, v in edges:
        k = _edge_key(u, v)
        if k not in link_map:
            missing.append(k)
            capacities.append(np.nan)
        else:
            capacities.append(link_map[k])
    if missing:
        raise ValueError(f"missing measured link(s): {missing}")

    n = len(manifest["nodes"])
    speed = np.zeros(n, dtype=float)
    capacity = np.zeros(n, dtype=float)
    for r in servers_df.itertuples(index=False):
        i = int(r.node_id)
        if i < 0 or i >= n:
            raise ValueError(f"server benchmark refers to invalid node {i}")
        speed[i] = max(float(r.compute_units_per_s), 1e-9)
        capacity[i] = max(float(r.capacity_units), 1e-9)



    positive_speed = speed[speed > 0]
    positive_capacity = capacity[capacity > 0]
    speed_floor = float(np.min(positive_speed)) * 0.1 if positive_speed.size else 1e-3
    cap_floor = float(np.min(positive_capacity)) * 0.1 if positive_capacity.size else 1e-3
    speed[speed <= 0] = speed_floor
    capacity[capacity <= 0] = cap_floor

    workflows = [tuple(map(int, w["loop"])) for w in manifest["workflows"]]
    cx = complex_from_graph(n, edges, workflows)

    return Plant(
        cx=cx,
        server_speed=speed,
        server_capacity=capacity,
        link_capacity=np.asarray(capacities, dtype=float),
        workflows=workflows,
        gateways=[int(x) for x in manifest["gateways"]],
        servers=[int(x) for x in manifest["servers"]],
    )

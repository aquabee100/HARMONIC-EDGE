from __future__ import annotations
from pathlib import Path
import json


def load_manifest(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_manifest(data)
    return data


def validate_manifest(m: dict) -> None:
    nodes = m.get("nodes", [])
    if not nodes:
        raise ValueError("manifest.nodes must be non-empty")
    ids = [int(n["id"]) for n in nodes]
    if sorted(ids) != list(range(len(ids))):
        raise ValueError("node ids must be contiguous integers 0..N-1")

    node_set = set(ids)
    edges = m.get("edges", [])
    if not edges:
        raise ValueError("manifest.edges must be non-empty")
    edge_set = set()
    for e in edges:
        u, v = int(e[0]), int(e[1])
        if u == v or u not in node_set or v not in node_set:
            raise ValueError(f"invalid edge {(u, v)}")
        edge_set.add(tuple(sorted((u, v))))

    for w in m.get("workflows", []):
        loop = [int(x) for x in w["loop"]]
        if len(loop) < 3:
            raise ValueError("workflow loops need at least three nodes")
        if any(x not in node_set for x in loop):
            raise ValueError(f"workflow contains unknown node: {loop}")
        for a, b in zip(loop, loop[1:] + loop[:1]):
            if tuple(sorted((a, b))) not in edge_set:
                raise ValueError(
                    f"workflow {w.get('name', '')} uses missing physical edge {(a, b)}"
                )

    servers = set(int(x) for x in m.get("servers", []))
    gateways = set(int(x) for x in m.get("gateways", []))
    if not servers or not gateways:
        raise ValueError("manifest needs non-empty servers and gateways")
    if not servers.issubset(node_set) or not gateways.issubset(node_set):
        raise ValueError("servers/gateways must refer to manifest nodes")
    if servers.intersection(gateways):
        raise ValueError("gateway and candidate-server sets must be disjoint")

    for w in m.get("workflows", []):
        origin = int(w["loop"][0])
        if origin not in gateways:
            raise ValueError(
                f"workflow {w.get('name', '')} must start at a registered gateway; got {origin}"
            )

from __future__ import annotations

import numpy as np
import networkx as nx

from r8_common import REGIMES
from harmonic_coop.cell_complex import CellComplex
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.scenario import Plant, Task


class Topology:
    def __init__(self, name, n_nodes, edges, registered, unregistered, servers, field, meta=None):
        self.name, self.n_nodes, self.edges = name, n_nodes, edges
        self.registered, self.unregistered = registered, unregistered
        self.servers, self.field, self.meta = servers, field, meta or {}


def _add_path(edges, nodes, close=False):
    for a, b in zip(nodes, nodes[1:]):
        edges.append((a, b))
    if close:
        edges.append((nodes[-1], nodes[0]))


def genind(seed: int, n_backbone: int = 6, n_cells: int = 6, cell_size=(4, 6),
           devices_per_switch=(0, 2), p_dual_homed: float = 0.5, p_cross: float = 0.15) -> Topology:
    rng = np.random.default_rng(seed)
    nid = 0
    edges, registered, unregistered = [], [], []
    backbone = list(range(n_backbone)); nid = n_backbone
    _add_path(edges, backbone, close=True)
    unregistered.append(tuple(backbone))
    servers = list(backbone)
    field = []
    kinds = rng.choice(["ring", "ring", "line", "star"], size=n_cells)
    if "ring" not in kinds:
        kinds[0] = "ring"
    for c in range(n_cells):
        size = int(rng.integers(cell_size[0], cell_size[1] + 1))
        cell = list(range(nid, nid + size)); nid += size
        up = backbone[c % n_backbone]
        if kinds[c] == "ring":
            _add_path(edges, cell, close=True)
            registered.append(tuple(cell))
        elif kinds[c] == "line":
            _add_path(edges, cell)
        else:
            for v in cell[1:]:
                edges.append((cell[0], v))
        edges.append((up, cell[0]))
        if kinds[c] != "star" and rng.random() < p_dual_homed:
            up2 = backbone[(c + 1) % n_backbone]
            tail = cell[-1] if kinds[c] == "line" else cell[size // 2]
            edges.append((up2, tail))
            path = cell[: cell.index(tail) + 1]
            loop = [up] + path + [up2]
            unregistered.append(tuple(loop))
        field.extend(cell)
        for v in list(cell):
            for _ in range(int(rng.integers(devices_per_switch[0], devices_per_switch[1] + 1))):
                edges.append((v, nid)); field.append(nid); nid += 1
    G = nx.Graph(); G.add_edges_from(edges)
    cell_switches = [v for v in field if G.degree(v) >= 2]
    for _ in range(int(p_cross * n_cells * 2)):
        a, b = rng.choice(cell_switches, size=2, replace=False)
        if not G.has_edge(int(a), int(b)):
            edges.append((int(a), int(b))); G.add_edge(int(a), int(b))
    return Topology("genind", nid, edges, registered, unregistered, servers, field,
                    {"kinds": list(map(str, kinds))})


def ringofrings(seed: int, n_backbone: int = 6, n_sub: int = 5, sub_size=(4, 6), n_interconnect: int = 3) -> Topology:
    rng = np.random.default_rng(seed)
    edges, registered = [], []
    backbone = list(range(n_backbone)); nid = n_backbone
    _add_path(edges, backbone, close=True)
    field, subs = [], []
    for s in range(n_sub):
        size = int(rng.integers(sub_size[0], sub_size[1] + 1))
        a, b = backbone[s % n_backbone], backbone[(s + 1) % n_backbone]
        sub = list(range(nid, nid + size)); nid += size
        _add_path(edges, sub)
        edges.append((a, sub[0])); edges.append((sub[-1], b))
        registered.append(tuple([a] + sub + [b]))
        field.extend(sub)
        subs.append(sub)
    for i in range(min(n_interconnect, n_sub - 1)):
        u, v = subs[i][-1], subs[i + 1][0]
        edges.append((u, v))
    for v in list(field):
        if rng.random() < 0.5:
            edges.append((v, nid)); field.append(nid); nid += 1
    return Topology("ringofrings", nid, edges, registered, [tuple(backbone)], list(backbone), field)


def mesh(seed: int, n: int = 40, radius: float = 0.2, register_frac: float = 0.7, n_servers: int = 6) -> Topology:
    rng = np.random.default_rng(seed)
    for attempt in range(5000):
        G = nx.random_geometric_graph(n, radius, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G):
            break
    else:
        raise RuntimeError("could not build connected mesh")
    edges = [tuple(sorted(e)) for e in G.edges()]
    cycles = [tuple(c) for c in nx.cycle_basis(G) if len(c) >= 3]
    cycles.sort(key=len)
    k = int(round(register_frac * len(cycles)))
    registered, unregistered = cycles[:k], cycles[k:]
    deg = sorted(G.degree, key=lambda x: -x[1])
    servers = [int(v) for v, _ in deg[:n_servers]]
    field = [v for v in range(n) if v not in servers]
    return Topology("mesh", n, edges, registered, unregistered, servers, field,
                    {"nonplanar": not nx.check_planarity(G)[0]})


def build_complex(topo: Topology) -> CellComplex:
    cx = CellComplex(topo.n_nodes, topo.edges, topo.registered)
    cx.check_chain_complex()
    return cx


def build_instance_from_topology(topo: Topology, seed: int, regime: str, K: int, n_servers: int = 4,
                                 cx: CellComplex | None = None, Hs=None):
    cap_scale, routing_window, loaded = REGIMES[regime]
    cx = cx or build_complex(topo)
    Hs = Hs or harmonic_basis(cx)
    rng = np.random.default_rng(3_026_000 + seed)
    servers = list(topo.servers)
    if len(servers) > n_servers:
        idx = rng.choice(len(servers), size=n_servers, replace=False)
        servers = sorted(int(servers[i]) for i in idx)
    server_set = set(servers)
    speed = np.full(cx.n_nodes, 0.35)
    speed[servers] = rng.uniform(0.85, 1.90, size=len(servers))
    queue_cap = np.full(cx.n_nodes, 100.0)
    queue_cap[servers] = rng.uniform(15.0, 27.0, size=len(servers))
    link_cap = cap_scale * rng.uniform(1.80, 3.80, size=cx.n_edges)
    faces = list(cx.faces)
    usable = [f for f in range(len(faces)) if any(v not in server_set for v in faces[f])]
    wf_ids = [usable[i % len(usable)] for i in rng.permutation(len(usable))][:K]
    while len(wf_ids) < K:
        wf_ids.append(usable[len(wf_ids) % len(usable)])
    workflows = faces
    gateways = [v for v in range(cx.n_nodes) if v not in server_set]
    plant = Plant(cx, speed, queue_cap, link_cap, workflows, gateways, servers)
    arrivals = np.sort(rng.uniform(0.0, 0.30, size=K))
    median_speed = float(np.median(speed[servers]))
    median_link = float(np.median(link_cap))
    tasks = []
    for k in range(K):
        face = faces[wf_ids[k]]
        cands = [v for v in face if v not in server_set]
        fo = topo.meta.get("face_origins")
        if fo and fo[wf_ids[k]]:
            cands = [v for v in fo[wf_ids[k]] if v not in server_set] or cands
        origin = int(cands[int(rng.integers(len(cands)))])
        n_stage = 4
        stage_load = rng.uniform(0.55, 1.35, size=n_stage)
        data_size = rng.uniform(0.42, 0.96, size=n_stage)
        expected_compute = float(np.sum(stage_load)) / max(median_speed, 1e-9)
        expected_network = 3.0 * float(data_size[0]) / max(median_link, 1e-9)
        deadline = float(arrivals[k] + 0.84 * (expected_compute + expected_network + 0.2))
        tasks.append(Task(k, int(wf_ids[k]), float(arrivals[k]), deadline, stage_load, data_size, origin))
    link_state = np.zeros(cx.n_edges)
    server_state = np.zeros(cx.n_nodes)
    if loaded:
        t = float(max(arrivals))
        link_state = t + rng.uniform(0.0, 0.18, size=cx.n_edges)
        server_state[servers] = t + rng.uniform(0.0, 0.40, size=len(servers))
    kwargs = dict(batch_size=K, routing_window=routing_window, candidate_pool=None, max_coordinate_passes=3,
                  pairwise_refinement=True, max_pairwise_passes=2, deadline_penalty=8.0, weight_network=0.25,
                  weight_energy=0.02, backlog_cost=1.0, congestion_weight=1.0, control_fraction=0.15,
                  search_solver_tol=1e-7, final_solver_tol=1e-7, precomputed_harmonic=Hs)
    return plant, tasks, kwargs, link_state, server_state


def describe(topo: Topology) -> dict:
    cx = build_complex(topo)
    H = harmonic_basis(cx)
    G = nx.Graph(); G.add_edges_from(topo.edges)
    return {"family": topo.name, "n_nodes": cx.n_nodes, "n_edges": cx.n_edges, "n_registered": cx.n_faces,
            "cycle_rank": cx.n_edges - cx.n_nodes + 1, "beta_1": H.beta_1,
            "avg_degree": 2 * cx.n_edges / cx.n_nodes, "diameter": nx.diameter(G),
            "planar": bool(nx.check_planarity(G)[0])}


if __name__ == "__main__":
    for f, kw in ((genind, {}), (genind, dict(n_backbone=8, n_cells=10)), (ringofrings, {}),
                  (mesh, {}), (mesh, dict(n=70, radius=0.15))):
        for s in (1, 2):
            print(describe(f(s, **kw)))


GENESIS_DIR = __import__("pathlib").Path(__file__).resolve().parent / "genesis_topologies"


def genesis(name: str) -> Topology:
    G0 = nx.read_graphml(GENESIS_DIR / f"{name}.graphml")
    names = sorted(G0.nodes())
    idx = {n: i for i, n in enumerate(names)}
    G = nx.Graph()
    G.add_nodes_from(range(len(names)))
    for a, b in G0.edges():
        G.add_edge(idx[a], idx[b])
    attr = {idx[n]: d for n, d in G0.nodes(data=True)}
    edges = sorted(tuple(sorted(e)) for e in G.edges())
    role = lambda v: attr[v]["role"]
    layer = lambda v: attr[v]["layer"]
    core_nodes = sorted(v for v in G if role(v) in ("SWITCH", "ROUTER"))
    core = nx.Graph(); core.add_nodes_from(core_nodes)
    core.add_edges_from((a, b) for a, b in edges if a in core.nodes and b in core.nodes)

    def process_node(v):
        return role(v) == "ROUTER" or layer(v) == "PROCESS"

    proc = core.subgraph(sorted(v for v in core_nodes if process_node(v)))

    def ordered_basis(H):
        out = []
        for comp in sorted((sorted(c) for c in nx.connected_components(H)), key=lambda c: c[0]):
            out += [tuple(c) for c in nx.cycle_basis(H.subgraph(comp), root=comp[0])]
        return out

    registered = ordered_basis(proc)
    unregistered = ordered_basis(core)
    servers = [v for v in G if role(v) == "SERVER"]
    ORDER = ["PROCESS", "AGGREGATED_CONTROL", "CONNECTIVITY", "ENTERPRISE"]
    ctrl_layers = sorted({layer(v) for v in G if role(v) == "CONTROLLER" and layer(v) != "PROCESS"})
    top = [max(ctrl_layers, key=lambda l: ORDER.index(l) if l in ORDER else -1)] if ctrl_layers else []
    servers += [v for v in G if role(v) == "CONTROLLER" and layer(v) in top]
    field = [v for v in G if role(v) == "CONTROLLER" and layer(v) == "PROCESS"]
    t = Topology("genesis", len(names), edges, registered, unregistered, sorted(servers), field,
                 {"source": name, "names": names})
    t.meta["face_origins"] = [
        sorted({c for v in loop for c in G.neighbors(v) if role(c) == "CONTROLLER" and layer(c) == "PROCESS"})
        for loop in registered]
    return t


GENESIS_PLANTS = sorted(p.stem for p in GENESIS_DIR.glob("*.graphml")) if GENESIS_DIR.exists() else []
GENESIS_STOCK = [n for n in GENESIS_PLANTS if n.split("_")[0] in ("SWaT", "EPIC")]

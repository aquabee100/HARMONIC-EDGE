"""Matched coordinate and workflow-mechanism controls for R5-A4."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from itertools import combinations
from typing import Iterable

import networkx as nx
import numpy as np
from scipy.linalg import null_space, orth

from .cell_complex import CellComplex
from .hodge import HarmonicSpace
from .multicommodity import generic_stacked_nullspace


def rotated_generic_nullspace(cx: CellComplex, seed: int = 0) -> HarmonicSpace:
    """Generic stacked-nullspace basis with a deterministic orthogonal rotation."""
    N = generic_stacked_nullspace(cx)
    r = N.shape[1]
    if r == 0:
        return HarmonicSpace(np.zeros((cx.n_edges, 0)), 0)
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((r, r)))
    H = N @ Q
    return HarmonicSpace(H=np.asarray(H, float), beta_1=r)


def graph_cycle_constrained_basis(cx: CellComplex, tol: float = 1e-9) -> HarmonicSpace:
    """Build ker(B1) from a graph cycle basis, then impose B2.T x = 0.

    This control never forms the Hodge Laplacian and does not take the nullspace
    of the stacked matrix directly. It first creates a fundamental graph-cycle
    coordinate matrix C and then eliminates coefficients violating face
    orthogonality. The resulting physical subspace must equal H1.
    """
    G = nx.Graph()
    G.add_nodes_from(range(cx.n_nodes))
    G.add_edges_from(cx.edges)
    cycles = nx.cycle_basis(G)
    edge_index = {}
    for e, (u, v) in enumerate(cx.edges):
        edge_index[(u, v)] = (e, 1.0)
        edge_index[(v, u)] = (e, -1.0)
    cols = []
    for cyc in cycles:
        z = np.zeros(cx.n_edges)
        closed = list(cyc) + [cyc[0]]
        for u, v in zip(closed[:-1], closed[1:]):
            e, sign = edge_index[(int(u), int(v))]
            z[e] += sign
        cols.append(z)
    C = np.column_stack(cols) if cols else np.zeros((cx.n_edges, 0))
    if C.shape[1] == 0:
        return HarmonicSpace(np.zeros((cx.n_edges, 0)), 0)
    M = cx.B2.T @ C if cx.n_faces else np.zeros((0, C.shape[1]))
    Z = null_space(M, rcond=tol) if M.size else np.eye(C.shape[1])
    physical = C @ Z
    H = orth(physical, rcond=tol) if physical.size else np.zeros((cx.n_edges, 0))
    if H.size == 0:
        H = np.zeros((cx.n_edges, 0))

    if np.linalg.norm(cx.B1 @ H) > 1e-7:
        raise RuntimeError("graph-cycle basis violates node conservation")
    if cx.n_faces and np.linalg.norm(cx.B2.T @ H) > 1e-7:
        raise RuntimeError("graph-cycle basis violates face orthogonality")
    return HarmonicSpace(H=np.asarray(H, float), beta_1=int(H.shape[1]))


def projector_gap(a: HarmonicSpace, b: HarmonicSpace) -> float:
    Pa = a.H @ a.H.T if a.beta_1 else np.zeros((a.H.shape[0], a.H.shape[0]))
    Pb = b.H @ b.H.T if b.beta_1 else np.zeros_like(Pa)
    return float(np.linalg.norm(Pa - Pb, ord=2))


def face_overlap_matrix(cx: CellComplex) -> np.ndarray:
    """Absolute shared-edge count between face columns."""
    if cx.n_faces == 0:
        return np.zeros((0, 0))
    A = np.abs(cx.B2) > 0
    O = A.T.astype(int) @ A.astype(int)
    np.fill_diagonal(O, 0)
    return O.astype(float)


def select_active_faces_by_overlap(cx: CellComplex, n_active: int = 4) -> dict[str, tuple[int, ...]]:
    """Choose low, medium, and high structural-overlap active-face sets.

    The complete complex, graph, resources, beta1, and face count stay fixed;
    only which registered faces are activated by tasks changes.
    """
    if cx.n_faces < n_active:
        raise ValueError("not enough faces")
    O = face_overlap_matrix(cx)
    records = []
    for combo in combinations(range(cx.n_faces), n_active):
        score = sum(O[i, j] for i, j in combinations(combo, 2))
        records.append((float(score), tuple(int(x) for x in combo)))
    records.sort(key=lambda x: (x[0], x[1]))
    lo = records[0]
    hi = records[-1]
    midpoint = 0.5 * (lo[0] + hi[0])
    med = min(records, key=lambda x: (abs(x[0] - midpoint), x[1]))
    return {"low": lo[1], "medium": med[1], "high": hi[1]}


def active_overlap_score(cx: CellComplex, face_ids: Iterable[int]) -> float:
    ids = tuple(int(x) for x in face_ids)
    O = face_overlap_matrix(cx)
    return float(sum(O[i, j] for i, j in combinations(ids, 2)))


@dataclass(frozen=True)
class WorkflowProvenance:
    campaign: str
    workload_source: str
    one_skeleton_source: str
    face_attachment_source: str
    signature_magnitude_source: str
    evidence_class: str
    permitted_claim: str
    prohibited_claim: str


def workflow_provenance_registry() -> list[WorkflowProvenance]:
    """Authoritative claim-scope registry for current experiments."""
    return [
        WorkflowProvenance(
            "Synthetic N30/N60", "Seeded modeled IIoT micro-batches",
            "Modeled grid communication graph", "Engineer-registered modeled grid-cell workflow faces",
            "Precommitted normalized control fraction sweep", "fully modeled mechanism experiment",
            "workflow-signature-constrained synthetic evaluation",
            "physical plant deployment or externally protocol-approved face reconstruction",
        ),
        WorkflowProvenance(
            "Fixed-skeleton topology controls", "Paired seeded modeled tasks",
            "Fixed modeled grid one-skeleton", "Nested modeled operational faces",
            "Precommitted normalized control fraction", "controlled topology mechanism experiment",
            "fixed-one-skeleton topology-dependent action evidence",
            "proof that a specific real plant uses these exact faces",
        ),
        WorkflowProvenance(
            "Alibaba", "Alibaba 2021 production call/load trace",
            "Modeled communication graph", "Modeled workflow-face attachment informed by trace dependencies",
            "Exogenous modeled payload/control ratio", "production-workload trace-driven simulation",
            "trace-driven workload validation of the frozen model",
            "Alibaba physical-network or protocol-face validation",
        ),
        WorkflowProvenance(
            "SWaT", "SWaT historian activity and documented logical roles",
            "Modeled communication graph", "Modeled faces informed by sensor/actuator process context",
            "Exogenous modeled payload/control ratio", "industrial-activity trace-driven simulation",
            "industrial-context trace-driven validation",
            "reconstruction of the physical SWaT network or complete protocol conformance",
        ),
        WorkflowProvenance(
            "UV worked example", "Pedagogical SWaT-inspired logical transaction",
            "Explicit illustrative graph", "Explicit illustrative overlapping faces",
            "Illustrative normalized control/acknowledgement fraction", "worked semantic example",
            "demonstration of the face-integral invariant",
            "measured SWaT communication transaction or packet-order guarantee",
        ),
    ]


def registry_as_dicts() -> list[dict]:
    return [asdict(x) for x in workflow_provenance_registry()]

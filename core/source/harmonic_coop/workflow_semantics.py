"""Operational semantics for HARMONIC-COOP face constraints.

The algebraic quantity ``B2.T @ x`` is the vector of oriented face integrals
(discrete curl/signature) of an edge-volume signal ``x``.  A workflow target is
not created by topology alone.  It must start from an independently registered
operational edge template ``y`` and is then represented as

    c = B2.T @ y.

The registered experiments use the canonical face template ``y = B2 @ q``.
For that special case ``c = B2.T @ B2 @ q``.  This construction guarantees
joint algebraic consistency, but the physical meaning of ``q`` must be supplied
by the workflow protocol (for example, a prescribed control/acknowledgement
transaction volume).  The constraint preserves the template's face-integral
signature; it is not, by itself, a packet-order or per-edge minimum-flow rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .cell_complex import CellComplex
from .feasible_flow import particular_flow


@dataclass(frozen=True)
class WorkflowSignature:
    """A protocol-approved edge template and its face-integral target."""

    edge_template: np.ndarray
    target: np.ndarray
    activation: np.ndarray
    face_gram: np.ndarray
    face_id: int | None = None
    magnitude: float | None = None


@dataclass(frozen=True)
class WorkedWorkflowExample:
    """Numerical record for the two-overlapping-face industrial example."""

    complex: CellComplex
    node_roles: Mapping[int, str]
    edge_labels: tuple[str, ...]
    b: np.ndarray
    activation: np.ndarray
    target: np.ndarray
    graph_transport: np.ndarray
    workflow_cycle: np.ndarray
    canonical_feasible_flow: np.ndarray
    minimum_norm_particular: np.ndarray


def face_gram(cx: CellComplex) -> np.ndarray:
    """Return the face-overlap Gram matrix ``G2 = B2.T @ B2``."""

    return cx.B2.T @ cx.B2


def target_from_edge_template(cx: CellComplex, edge_template: np.ndarray) -> np.ndarray:
    """Return the face-integral signature of an operational edge template."""

    y = np.asarray(edge_template, dtype=float).reshape(-1)
    if y.size != cx.n_edges:
        raise ValueError("edge_template must have length |E|")
    return cx.B2.T @ y


def canonical_face_signature(
    cx: CellComplex,
    face_id: int,
    magnitude: float,
) -> WorkflowSignature:
    """Create the registered one-face canonical workflow signature.

    ``magnitude`` is a protocol-level signed transaction volume, not a free
    optimizer variable.  For one activated face ``f`` the activation vector is
    ``q = magnitude * e_f`` and the canonical edge template is ``B2 @ q``.
    Shared edges make other components of ``c`` nonzero through the off-diagonal
    entries of ``B2.T @ B2``.
    """

    if cx.n_faces == 0:
        raise ValueError("the cell complex has no faces")
    if not (0 <= int(face_id) < cx.n_faces):
        raise ValueError("face_id is outside the cell complex")
    q = np.zeros(cx.n_faces, dtype=float)
    q[int(face_id)] = float(magnitude)
    y = cx.B2 @ q
    G = face_gram(cx)
    c = G @ q
    return WorkflowSignature(
        edge_template=y,
        target=c,
        activation=q,
        face_gram=G,
        face_id=int(face_id),
        magnitude=float(magnitude),
    )


def workflow_signature_residual(
    cx: CellComplex,
    flow: np.ndarray,
    target: np.ndarray,
) -> float:
    """Euclidean residual ``||B2.T x - c||_2``."""

    x = np.asarray(flow, dtype=float).reshape(-1)
    c = np.asarray(target, dtype=float).reshape(-1)
    if x.size != cx.n_edges:
        raise ValueError("flow must have length |E|")
    if c.size != cx.n_faces:
        raise ValueError("target must have length |F|")
    return float(np.linalg.norm(cx.B2.T @ x - c))


def representability_residual(cx: CellComplex, target: np.ndarray) -> float:
    """Distance of ``target`` from ``im(B2.T)``.

    This is zero for every target of the form ``B2.T @ y`` and, equivalently,
    for every target in ``im(B2.T @ B2)``.
    """

    c = np.asarray(target, dtype=float).reshape(-1)
    if c.size != cx.n_faces:
        raise ValueError("target must have length |F|")
    if cx.n_faces == 0:
        return float(np.linalg.norm(c))
    G = face_gram(cx)
    q = np.linalg.pinv(G) @ c
    return float(np.linalg.norm(G @ q - c))


def build_uv_dechlorination_example(
    payload_volume: float = 1.0,
    control_fraction: float = 0.15,
) -> WorkedWorkflowExample:
    """Build a transparent SWaT-inspired overlapping-workflow example.

    The first face models an authenticated FIT401 -> edge controller -> UV401
    -> PLC acknowledgement loop.  The second face models an overlapping P4/P5
    coordination loop sharing the controller-actuator channel.  SWaT motivates
    the logical roles only; the communication one-skeleton is an explicit model,
    not a reconstruction of the physical SWaT network.

    A graph-only shortcut carries the input payload from sensor gateway to edge
    controller but has zero face signature.  Adding the registered cyclic
    transaction template preserves the same source-sink balance and exactly
    meets the two coupled face targets.
    """

    if payload_volume <= 0:
        raise ValueError("payload_volume must be positive")
    if control_fraction < 0:
        raise ValueError("control_fraction must be non-negative")

    node_roles = {
        0: "FIT401 sensor gateway",
        1: "edge controller / offload server",
        2: "UV401 actuator gateway",
        3: "PLC acknowledgement gateway",
        4: "generic IP transit router",
        5: "authenticated control gateway",
        6: "P5 coordination controller",
        7: "MV501 actuator gateway",
    }
    edges = [
        (0, 4),
        (4, 1),
        (0, 5),
        (5, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (1, 6),
        (6, 7),
        (7, 2),
    ]
    edge_labels = (
        "FIT401->IP router",
        "IP router->edge controller",
        "FIT401->authenticated gateway",
        "authenticated gateway->edge controller",
        "edge controller->UV401 gateway",
        "UV401 gateway->PLC acknowledgement",
        "PLC acknowledgement->FIT401 gateway",
        "edge controller->P5 coordinator",
        "P5 coordinator->MV501 gateway",
        "MV501 gateway->UV401 gateway",
    )
    faces = [
        (0, 5, 1, 2, 3),
        (1, 6, 7, 2),
    ]
    cx = CellComplex(n_nodes=8, edges=edges, faces=faces)
    cx.check_chain_complex()

    graph_transport = np.zeros(cx.n_edges, dtype=float)
    graph_transport[0] = float(payload_volume)
    graph_transport[1] = float(payload_volume)
    b = cx.B1 @ graph_transport

    signature = canonical_face_signature(
        cx,
        face_id=0,
        magnitude=float(control_fraction * payload_volume),
    )
    canonical_feasible = graph_transport + signature.edge_template
    rhs = np.concatenate([b, signature.target])
    A = np.vstack([cx.B1, cx.B2.T])
    minimum_norm = particular_flow(cx, b, signature.target)

    if np.linalg.norm(A @ canonical_feasible - rhs) > 1e-10:
        raise RuntimeError("worked example canonical flow is not jointly feasible")

    return WorkedWorkflowExample(
        complex=cx,
        node_roles=node_roles,
        edge_labels=edge_labels,
        b=b,
        activation=signature.activation,
        target=signature.target,
        graph_transport=graph_transport,
        workflow_cycle=signature.edge_template,
        canonical_feasible_flow=canonical_feasible,
        minimum_norm_particular=minimum_norm,
    )

from __future__ import annotations

import numpy as np

from harmonic_coop import (
    CellComplex,
    build_uv_dechlorination_example,
    canonical_face_signature,
    representability_residual,
    target_from_edge_template,
    workflow_signature_residual,
)
from harmonic_coop.feasible_flow import particular_flow


def test_registered_target_is_signature_of_edge_template():
    ex = build_uv_dechlorination_example()
    assert np.allclose(target_from_edge_template(ex.complex, ex.workflow_cycle), ex.target)


def test_graph_shortcut_preserves_balance_but_violates_workflow_signature():
    ex = build_uv_dechlorination_example()
    assert np.linalg.norm(ex.complex.B1 @ ex.graph_transport - ex.b) < 1e-12
    assert workflow_signature_residual(ex.complex, ex.graph_transport, ex.target) > 0.1


def test_canonical_transport_plus_cycle_is_jointly_feasible():
    ex = build_uv_dechlorination_example()
    assert np.linalg.norm(ex.complex.B1 @ ex.canonical_feasible_flow - ex.b) < 1e-12
    assert workflow_signature_residual(ex.complex, ex.canonical_feasible_flow, ex.target) < 1e-12


def test_shared_edge_creates_nonlocal_face_target_component():
    ex = build_uv_dechlorination_example()
    G = ex.complex.B2.T @ ex.complex.B2
    assert G[0, 1] == -1.0
    assert G[1, 0] == -1.0
    assert ex.activation[1] == 0.0
    assert ex.target[1] != 0.0


def test_minimum_norm_particular_satisfies_same_semantic_contract():
    ex = build_uv_dechlorination_example()
    x = particular_flow(ex.complex, ex.b, ex.target)
    assert np.linalg.norm(ex.complex.B1 @ x - ex.b) < 1e-10
    assert workflow_signature_residual(ex.complex, x, ex.target) < 1e-10


def test_target_space_identity_does_not_require_full_column_rank():

    edges = [(0, 1), (1, 2), (2, 0)]
    cx = CellComplex(3, edges, [(0, 1, 2), (0, 1, 2)])
    y = np.array([0.3, 0.2, 0.1])
    c = cx.B2.T @ y
    assert np.linalg.matrix_rank(cx.B2) == 1
    assert representability_residual(cx, c) < 1e-12


def test_face_orientation_is_coordinate_covariant():
    ex = build_uv_dechlorination_example()
    cx = ex.complex
    rev = CellComplex(cx.n_nodes, cx.edges, [tuple(reversed(cx.faces[0])), cx.faces[1]])
    D = np.diag([-1.0, 1.0])
    q_rev = D @ ex.activation
    y_rev = rev.B2 @ q_rev
    c_rev = rev.B2.T @ y_rev
    assert np.allclose(y_rev, ex.workflow_cycle)
    assert np.allclose(c_rev, D @ ex.target)


def test_signature_magnitude_scales_with_registered_transaction_volume():
    ex = build_uv_dechlorination_example(payload_volume=2.0, control_fraction=0.1)
    sig = canonical_face_signature(ex.complex, 0, 0.2)
    assert np.allclose(ex.activation, sig.activation)
    assert np.allclose(ex.target, sig.target)

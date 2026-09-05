import numpy as np

from harmonic_coop.cell_complex import CellComplex
from harmonic_coop.dynamic_offloading import _structural_bridge_edges


def test_structural_bridge_certificate_finds_leaf_only():
    cx = CellComplex(
        4,
        [(0, 1), (1, 2), (2, 0), (2, 3)],
        [(0, 1, 2)],
    )
    assert np.array_equal(_structural_bridge_edges(cx.B1), np.asarray([3]))


def test_parallel_channels_are_not_misclassified_as_bridges():


    cx = CellComplex(2, [(0, 1), (1, 0)], [])
    assert _structural_bridge_edges(cx.B1).size == 0


def test_registered_bridge_stress_leaf_edges_are_structural_bridges():
    edges = [
        (0, 1), (1, 2), (2, 3), (0, 3),
        (1, 4), (4, 5), (2, 5),
        (0, 6), (3, 7), (4, 8), (5, 9),
    ]
    cx = CellComplex(10, edges, [(0, 1, 2, 3)])
    expected = np.asarray([
        cx.edge_id(0, 6), cx.edge_id(3, 7),
        cx.edge_id(4, 8), cx.edge_id(5, 9),
    ])
    assert np.array_equal(_structural_bridge_edges(cx.B1), expected)

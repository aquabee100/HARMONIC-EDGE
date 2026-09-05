import numpy as np
import harmonic_coop as hc


def test_deprecated_reference_aliases_resolve():
    assert callable(hc.solve_multicommodity_full_reference)
    assert callable(hc.solve_multicommodity_full_oracle)
    assert callable(hc.compare_reduced_to_reference)
    assert callable(hc.compare_reduced_to_oracle)


def test_reference_comparison_exposes_preferred_and_legacy_keys():
    cx = hc.grid_2d_complex(3, 3, fill_fraction=1.0, seed=0)
    commodities = [
        hc.commodity_from_source_sink(
            cx, 0, 8, 0.2, workflow_face=0, workflow_magnitude=0.01
        )
    ]
    cost = hc.MultiCommodityCost(
        q=np.ones(cx.n_edges),
        d=np.zeros(cx.n_edges),
    )
    capacity = np.full(cx.n_edges, 10.0)
    reduced = hc.solve_multicommodity_harmonic(
        cx, commodities, cost, capacity
    )
    reference = hc.solve_multicommodity_full_reference(
        cx, commodities, cost, capacity
    )
    preferred = hc.compare_reduced_to_reference(reduced, reference)
    legacy = hc.compare_reduced_to_oracle(reduced, reference)

    assert "reference_capacity_violation" in preferred
    assert "reference_equality_violation" in preferred
    assert (
        legacy["oracle_capacity_violation"]
        == preferred["reference_capacity_violation"]
    )
    assert (
        legacy["oracle_equality_violation"]
        == preferred["reference_equality_violation"]
    )

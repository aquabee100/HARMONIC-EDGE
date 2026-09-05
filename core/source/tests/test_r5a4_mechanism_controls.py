from types import SimpleNamespace

import numpy as np

import harmonic_coop as hc
from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine
from stage3_configs import build_stage3_plant


def test_graph_cycle_control_spans_same_harmonic_subspace_on_n30():
    plant, _ = build_stage3_plant("N30", seed=0)
    hodge = hc.harmonic_basis(plant.cx)
    cycle = hc.graph_cycle_constrained_basis(plant.cx)
    assert cycle.beta_1 == hodge.beta_1
    assert hc.projector_gap(hodge, cycle) < 1e-10
    assert np.linalg.norm(plant.cx.B1 @ cycle.H) < 1e-9
    assert np.linalg.norm(plant.cx.B2.T @ cycle.H) < 1e-9


def test_active_face_overlap_control_is_ordered_and_nontrivial():
    plant, _ = build_stage3_plant("N30", seed=0)
    groups = hc.select_active_faces_by_overlap(plant.cx, n_active=4)
    scores = {name: hc.active_overlap_score(plant.cx, ids) for name, ids in groups.items()}
    assert scores["low"] <= scores["medium"] <= scores["high"]
    assert scores["low"] < scores["high"]
    assert all(len(ids) == 4 for ids in groups.values())


def test_workflow_provenance_registry_prevents_physical_validation_overclaim():
    rows = hc.registry_as_dicts()
    assert len(rows) >= 5
    by_campaign = {row["campaign"]: row for row in rows}
    assert "trace-driven" in by_campaign["Alibaba"]["permitted_claim"]
    assert "trace-driven" in by_campaign["SWaT"]["permitted_claim"]
    assert "physical-network" in by_campaign["Alibaba"]["prohibited_claim"]
    assert "physical SWaT network" in by_campaign["SWaT"]["prohibited_claim"]
    assert "externally protocol-approved" in by_campaign["Synthetic N30/N60"]["prohibited_claim"]


def test_adaptive_refinement_shortlist_uses_registered_two_percent_band():
    engine = SimpleNamespace(
        solver_mode="harmonic",
        harmonic_shortlist_size=3,
        adaptive_shortlist_min_size=2,
        adaptive_shortlist_relative_gap=0.02,
    )

    ambiguous = [(100.0, "a"), (100.8, "b"), (101.9, "c")]
    clear = [(100.0, "a"), (100.8, "b"), (102.1, "c")]
    selected_ambiguous = DynamicHarmonicOffloadingEngine._refinement_shortlist(engine, ambiguous)
    selected_clear = DynamicHarmonicOffloadingEngine._refinement_shortlist(engine, clear)
    assert len(selected_ambiguous) == 3
    assert len(selected_clear) == 2


def test_nonharmonic_control_refines_only_one_candidate():
    engine = SimpleNamespace(
        solver_mode="particular",
        harmonic_shortlist_size=3,
        adaptive_shortlist_min_size=2,
        adaptive_shortlist_relative_gap=0.02,
    )
    candidates = [(1.0, "a"), (1.1, "b"), (1.2, "c")]
    assert DynamicHarmonicOffloadingEngine._refinement_shortlist(engine, candidates) == candidates[:1]

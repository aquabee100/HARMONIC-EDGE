from harmonic_coop.final_policy import (
    R5_ADAPTIVE_SHORTLIST_MIN_SIZE,
    R5_ADAPTIVE_SHORTLIST_RELATIVE_GAP,
    R5_HARMONIC_SHORTLIST_SIZE,
    r5_final_policy_kwargs,
)


def test_r5_harmonic_policy_is_complete_feasibility_aware_and_adaptive_refine():
    kw = r5_final_policy_kwargs("harmonic")
    assert kw["candidate_pool"] is None
    assert kw["search_policy"] == "exhaustive_screen"
    assert kw["particular_screened_placement"] is True
    assert kw["feasibility_corrected_screening"] is True
    assert kw["harmonic_shortlist_size"] == R5_HARMONIC_SHORTLIST_SIZE == 3
    assert kw["adaptive_shortlist_min_size"] == R5_ADAPTIVE_SHORTLIST_MIN_SIZE == 2
    assert kw["adaptive_shortlist_relative_gap"] == R5_ADAPTIVE_SHORTLIST_RELATIVE_GAP == 0.02
    assert kw["pairwise_refinement"] is False
    assert kw["accelerated_exhaustive_screen"] is True


def test_r5_particular_control_has_matched_complete_server_product():
    kw = r5_final_policy_kwargs("particular", timeline_mode="wall_clock")
    assert kw["candidate_pool"] is None
    assert kw["search_policy"] == "exhaustive_screen"
    assert kw["particular_screened_placement"] is False
    assert kw["feasibility_corrected_screening"] is False
    assert kw["harmonic_shortlist_size"] == 1
    assert kw["adaptive_shortlist_min_size"] == 1
    assert kw["adaptive_shortlist_relative_gap"] is None
    assert kw["timeline_mode"] == "wall_clock"
    assert kw["accelerated_exhaustive_screen"] is True

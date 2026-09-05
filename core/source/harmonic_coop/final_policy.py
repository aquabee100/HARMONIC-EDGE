"""Frozen online policy configurations for HARMONIC-COOP.

The confirmatory R5-A11 policy is produced by ``r5a8_final_policy_kwargs``:
complete all-server feasibility-aware screening, harmonic feasibility repair,
harmonic-invariant-edge rejection, fixed top-three exact refinement, a shared
tail-latency safeguard, strict final certification, and deterministic
infeasible-batch decomposition. Earlier R4/R5 helpers remain only for
reproducing historical stages.
"""
from __future__ import annotations

FINAL_SEARCH_TOL = 1e-3
FINAL_SOLVER_TOL = 2e-5
FINAL_PAIRWISE_PASSES = 2


def final_policy_kwargs(method: str, *, timeline_mode: str = "execution_only") -> dict:
    if method not in {"harmonic", "particular"}:
        raise ValueError(f"unsupported final-policy method: {method}")
    return {
        "pairwise_refinement": True,
        "max_pairwise_passes": FINAL_PAIRWISE_PASSES,
        "particular_screened_placement": method == "harmonic",
        "search_solver_tol": FINAL_SEARCH_TOL,
        "final_solver_tol": FINAL_SOLVER_TOL,
        "timeline_mode": timeline_mode,
    }



R5_SEARCH_POLICY = "exhaustive_screen"
R5_MAX_EXHAUSTIVE_PLACEMENTS = 2000
R5_HARMONIC_SHORTLIST_SIZE = 3
R5_ADAPTIVE_SHORTLIST_MIN_SIZE = 2
R5_ADAPTIVE_SHORTLIST_RELATIVE_GAP = 0.02
R5_SHORTLIST_SOLVER_TOL = 1e-4


def r5_final_policy_kwargs(method: str, *, timeline_mode: str = "execution_only") -> dict:
    """Frozen R5 feasibility-aware complete-screen policy.

    The registered workload uses K=3 tasks per micro-batch.  All server
    assignments are screened.  Harmonic placement screening repairs
    particular-flow capacity false rejections through the minimum-norm
    harmonic feasibility projection, then always refines the best two placements and conditionally refines the
    third when its screen score lies within the registered 2% ambiguity band.  The particular control uses the same complete
    server product but has no harmonic feasibility or routing coordinates.
    """
    if method not in {"harmonic", "particular"}:
        raise ValueError(f"unsupported R5 final-policy method: {method}")
    return {
        "candidate_pool": None,
        "search_policy": R5_SEARCH_POLICY,
        "max_exhaustive_placements": R5_MAX_EXHAUSTIVE_PLACEMENTS,
        "pairwise_refinement": False,
        "particular_screened_placement": method == "harmonic",
        "feasibility_corrected_screening": method == "harmonic",
        "harmonic_shortlist_size": R5_HARMONIC_SHORTLIST_SIZE if method == "harmonic" else 1,
        "adaptive_shortlist_min_size": R5_ADAPTIVE_SHORTLIST_MIN_SIZE if method == "harmonic" else 1,
        "adaptive_shortlist_relative_gap": R5_ADAPTIVE_SHORTLIST_RELATIVE_GAP if method == "harmonic" else None,
        "accelerated_exhaustive_screen": True,
        "invariant_edge_tol": 1e-10,
        "split_infeasible_batches": True,
        "shortlist_solver_tol": R5_SHORTLIST_SOLVER_TOL,
        "search_solver_tol": FINAL_SEARCH_TOL,
        "final_solver_tol": FINAL_SOLVER_TOL,
        "timeline_mode": timeline_mode,
    }





R5A8_TAIL_LATENCY_WEIGHT = 0.5
R5A8_HARMONIC_SHORTLIST_SIZE = 3


def r5a8_final_policy_kwargs(method: str, *, timeline_mode: str = "execution_only") -> dict:
    """Frozen R5-A8 tail-risk-aware feasibility-corrected policy.

    The conventional batch-tail term is applied identically to the harmonic
    method and matched controls. HARMONIC-COOP screens every server assignment,
    repairs capacity false rejections in harmonic coordinates, exactly refines
    the best three screen placements, and strictly certifies the selected route.
    """
    kw = r5_final_policy_kwargs(method, timeline_mode=timeline_mode)
    kw["tail_latency_weight"] = R5A8_TAIL_LATENCY_WEIGHT
    if method == "harmonic":
        kw["harmonic_shortlist_size"] = R5A8_HARMONIC_SHORTLIST_SIZE
        kw["adaptive_shortlist_min_size"] = R5A8_HARMONIC_SHORTLIST_SIZE
        kw["adaptive_shortlist_relative_gap"] = None
    return kw




R6_SEARCH_POLICY = "certified_best_first"
R6_CERTIFIED_BOUND_SAFETY = 1e-7
R6_CERTIFIED_SOLVER_TOL = 1e-8


def r6_certified_policy_kwargs(
    method: str,
    *,
    timeline_mode: str = "execution_only",
    time_budget_s: float | None = None,
) -> dict:
    """Return the R6 certified-search policy configuration.

    In exact mode ``time_budget_s`` is ``None`` and the open list is exhausted
    or dominated by the incumbent. With a finite budget the returned batch
    decision carries a valid open-list lower bound and relative optimality gap.
    """
    if method not in {"harmonic", "particular"}:
        raise ValueError(f"unsupported R6 policy method: {method}")
    return {
        "candidate_pool": None,
        "search_policy": R6_SEARCH_POLICY,
        "pairwise_refinement": False,
        "particular_screened_placement": False,
        "feasibility_corrected_screening": False,
        "accelerated_exhaustive_screen": False,
        "invariant_edge_tol": 1e-10,
        "split_infeasible_batches": True,
        "tail_latency_weight": R5A8_TAIL_LATENCY_WEIGHT,
        "search_solver_tol": FINAL_SEARCH_TOL,
        "final_solver_tol": R6_CERTIFIED_SOLVER_TOL,
        "certified_time_budget_s": time_budget_s,
        "certified_bound_safety": R6_CERTIFIED_BOUND_SAFETY,
        "certified_use_queue_lp": False,
        "certified_use_invariant_certificate": True,
        "certified_use_capacity_lp": True,
        "certified_bound_model": "harmonic",
        "certified_branching_rule": "regret",
        "certified_use_greedy_warm_start": True,
        "certified_use_coupled_dual": False,
        "certified_coupled_sign_patterns": 8,
        "certified_coupled_dual_iterations": 3,
        "certified_use_screen_warm_start": True,
        "certified_use_assignment_lp_bound": True,
        "certified_use_calendar_bound": True,
        "certified_tangent_response_count": 0,
        "certified_dual_maxiter": 5,
        "certified_use_calendar_landscape": True,
        "certified_calendar_landscape_limit": 50000,
        "certified_screen_warm_start_size": 3,
        "certified_screen_warm_start_limit": 2000,
        "timeline_mode": timeline_mode,
    }

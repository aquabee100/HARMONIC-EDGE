"""Core implementation for HARMONIC-EDGE."""

from .cell_complex import (
    CellComplex,
    complex_from_graph,
    grid_2d_complex,
    ring_complex,
)
from .hodge import (
    hodge_laplacian,
    lower_laplacian,
    upper_laplacian,
    harmonic_basis,
    betti_1,
    hodge_decomposition,
    HarmonicSpace,
)
from .feasible_flow import (
    particular_flow,
    demand_vector_from_imbalance,
    feasibility_report,
    ParticularFlowOperator,
)
from .cost_model import QuadraticCost, congestion_cost, capacity_vector
from .harmonic_solver import (
    harmonic_offload,
    solve_quadratic_closed_form,
    solve_quadratic_capacity,
    solve_convex_general,
    HarmonicSolution,
)
from .baselines import (
    full_space_quadratic,
    full_space_kkt,
    greedy_min_cost_flow,
    backpressure_routing,
)
from .scenario import build_plant, generate_task_stream, Plant, Task
from .offloading import (
    OffloadingEngine,
    FullSpaceEngine,
    ParticularOnlyEngine,
    Decision,
    Allocation,
)
from .metrics import (
    summarise_decisions,
    harmonic_opportunity,
    objective_gap,
    RunMetrics,
)
from .experiments import (
    check_success_gates,
    timing_benchmark,
    fixed_N_varying_beta1,
    fixed_beta1_varying_N,
    anisotropy_sweep,
    GateReport,
)

from .multicommodity import (
    solve_multicommodity_full_oracle,
    compare_reduced_to_oracle,
    CommodityDemand,
    MultiCommodityCost,
    MultiCommoditySolution,
    workflow_curl_signal,
    commodity_from_source_sink,
    particular_flows,
    shared_physical_load,
    solve_multicommodity_harmonic,
    solve_multicommodity_harmonic_feasibility_projection,
    solve_multicommodity_full_reference,
    solve_multicommodity_shortest_path,
    compare_reduced_to_reference,
)
from .v2_validation import V2GateReport, run_v2_gates
from .dynamic_offloading import (
    DynamicHarmonicOffloadingEngine,
    DynamicDecision,
    BatchDecision,
    DynamicRunMetrics,
    summarise_dynamic_run,
)

__version__ = "5.0.0a4"

__all__ = [
    "CellComplex", "complex_from_graph", "grid_2d_complex", "ring_complex",
    "hodge_laplacian", "lower_laplacian", "upper_laplacian", "harmonic_basis",
    "betti_1", "hodge_decomposition", "HarmonicSpace",
    "particular_flow", "demand_vector_from_imbalance", "feasibility_report", "ParticularFlowOperator",
    "QuadraticCost", "congestion_cost", "capacity_vector",
    "harmonic_offload", "solve_quadratic_closed_form", "solve_quadratic_capacity",
    "solve_convex_general", "HarmonicSolution",
    "full_space_quadratic", "full_space_kkt", "greedy_min_cost_flow",
    "backpressure_routing",
    "build_plant", "generate_task_stream", "Plant", "Task",
    "OffloadingEngine", "FullSpaceEngine", "ParticularOnlyEngine",
    "Decision", "Allocation",
    "summarise_decisions", "harmonic_opportunity", "objective_gap", "RunMetrics",
    "check_success_gates", "timing_benchmark", "fixed_N_varying_beta1",
    "fixed_beta1_varying_N", "anisotropy_sweep", "GateReport",
    "CommodityDemand", "MultiCommodityCost", "MultiCommoditySolution",
    "workflow_curl_signal", "commodity_from_source_sink", "particular_flows",
    "shared_physical_load", "solve_multicommodity_harmonic",
    "solve_multicommodity_harmonic_feasibility_projection",
    "solve_multicommodity_full_reference", "solve_multicommodity_full_oracle",
    "solve_multicommodity_shortest_path", "compare_reduced_to_reference",
    "compare_reduced_to_oracle",
    "DynamicHarmonicOffloadingEngine", "DynamicDecision", "BatchDecision",
    "DynamicRunMetrics", "summarise_dynamic_run",
    "V2GateReport", "run_v2_gates",
    "__version__",
]

from .alibaba_trace import (
    AlibabaTraceCatalog,
    TraceReplayConfig,
    TraceBackground,
    TraceAwareDynamicEngine,
    WorkflowRecord,
)

__all__ += [
    "AlibabaTraceCatalog", "TraceReplayConfig", "TraceBackground",
    "TraceAwareDynamicEngine", "WorkflowRecord",
]


from .published_baselines import PublishedBaselineEngine, PublishedMode
__all__ += ["PublishedBaselineEngine", "PublishedMode"]

from .workflow_semantics import (
    WorkflowSignature,
    WorkedWorkflowExample,
    build_uv_dechlorination_example,
    canonical_face_signature,
    face_gram,
    representability_residual,
    target_from_edge_template,
    workflow_signature_residual,
)


from .published_baselines_r4a8 import (
    PublishedBaselineEngineR4A8, WorkflowConstrainedPublishedEngineR4A8, PublishedBaselinePolicyMixin,
    PublishedModeR4A8, PUBLISHED_METHODS_R4A8,
)
__all__ += [
    "PublishedBaselineEngineR4A8", "WorkflowConstrainedPublishedEngineR4A8", "PublishedBaselinePolicyMixin",
    "PublishedModeR4A8", "PUBLISHED_METHODS_R4A8",
]

from .mechanism_controls import (
    rotated_generic_nullspace, graph_cycle_constrained_basis, projector_gap,
    face_overlap_matrix, select_active_faces_by_overlap, active_overlap_score,
    workflow_provenance_registry, registry_as_dicts,
)
__all__ += [
    "rotated_generic_nullspace", "graph_cycle_constrained_basis", "projector_gap",
    "face_overlap_matrix", "select_active_faces_by_overlap", "active_overlap_score",
    "workflow_provenance_registry", "registry_as_dicts",
]

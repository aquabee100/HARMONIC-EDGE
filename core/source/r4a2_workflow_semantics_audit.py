"""Generate the R4-A2 operational face-semantics certificate and worked example."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from harmonic_coop import (
    build_uv_dechlorination_example,
    canonical_face_signature,
    representability_residual,
    workflow_signature_residual,
)
from harmonic_coop.multicommodity import workflow_curl_signal
from stage3_configs import build_stage3_plant
from stage5d_swat_adapter import SWaTTraceCatalog
from harmonic_coop.registered_environment import require_registered_environment


def _arr(x):
    return [float(v) for v in np.asarray(x, float).reshape(-1)]


def _draw_example(example, output: Path) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    positions = {
        0: (0.0, 1.0),
        4: (1.0, 1.65),
        1: (2.0, 1.0),
        5: (0.85, 0.25),
        2: (3.2, 0.25),
        3: (1.65, -0.55),
        6: (3.0, 1.75),
        7: (4.15, 1.05),
    }
    short = {
        0: "FIT401",
        1: "Edge",
        2: "UV401",
        3: "PLC ack",
        4: "IP",
        5: "Auth GW",
        6: "P5 ctrl",
        7: "MV501",
    }
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    ax.set_aspect("equal")
    ax.axis("off")
    for e, (u, v) in enumerate(example.complex.edges):
        x1, y1 = positions[u]
        x2, y2 = positions[v]
        style = "--" if e in (0, 1) else "-"
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "->",
                "linewidth": 1.2,
                "linestyle": style,
                "shrinkA": 13,
                "shrinkB": 13,
            },
        )
    for node, (x, y) in positions.items():
        ax.scatter([x], [y], s=360, facecolors="white", edgecolors="black", zorder=3)
        ax.text(x, y, short[node], ha="center", va="center", fontsize=8, weight="bold")
    ax.text(1.0, 1.92, "graph-only payload shortcut", fontsize=8, ha="center")
    ax.text(1.45, 0.52, "f0: FIT401-Edge-UV401-PLC closed transaction", fontsize=8, ha="center")
    ax.text(3.35, 1.45, "f1: overlapping P4-P5 transaction", fontsize=8, ha="center")
    ax.text(2.72, 0.66, "shared channel", fontsize=7, ha="center", rotation=-25)
    ax.set_xlim(-0.45, 4.65)
    ax.set_ylim(-0.95, 2.15)
    fig.tight_layout(pad=0.2)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def run(output_dir: Path, swat_dir: Path, figure_copy: Path | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    example = build_uv_dechlorination_example()
    cx = example.complex
    G = cx.B2.T @ cx.B2

    graph_balance_residual = float(np.linalg.norm(cx.B1 @ example.graph_transport - example.b))
    graph_signature = cx.B2.T @ example.graph_transport
    graph_signature_residual = workflow_signature_residual(cx, example.graph_transport, example.target)
    canonical_balance_residual = float(np.linalg.norm(cx.B1 @ example.canonical_feasible_flow - example.b))
    canonical_signature_residual = workflow_signature_residual(
        cx, example.canonical_feasible_flow, example.target
    )
    particular_balance_residual = float(np.linalg.norm(cx.B1 @ example.minimum_norm_particular - example.b))
    particular_signature_residual = workflow_signature_residual(
        cx, example.minimum_norm_particular, example.target
    )


    reversed_faces = [tuple(reversed(cx.faces[0])), cx.faces[1]]
    from harmonic_coop import CellComplex

    reversed_cx = CellComplex(cx.n_nodes, cx.edges, reversed_faces)
    D = np.diag([-1.0, 1.0])
    q_reversed = D @ example.activation
    edge_template_reversed = reversed_cx.B2 @ q_reversed
    target_reversed = reversed_cx.B2.T @ edge_template_reversed
    orientation_edge_error = float(np.linalg.norm(edge_template_reversed - example.workflow_cycle))
    orientation_target_error = float(np.linalg.norm(target_reversed - D @ example.target))

    edge_rows = []
    for e, (u, v) in enumerate(cx.edges):
        edge_rows.append(
            {
                "edge_id": e,
                "tail": u,
                "head": v,
                "label": example.edge_labels[e],
                "B2_face0": float(cx.B2[e, 0]),
                "B2_face1": float(cx.B2[e, 1]),
                "graph_transport": float(example.graph_transport[e]),
                "workflow_cycle": float(example.workflow_cycle[e]),
                "canonical_feasible_flow": float(example.canonical_feasible_flow[e]),
                "minimum_norm_particular": float(example.minimum_norm_particular[e]),
            }
        )
    pd.DataFrame(edge_rows).to_csv(output_dir / "r4a2_worked_example_edges.csv", index=False)
    pd.DataFrame(G, columns=["face0", "face1"], index=["face0", "face1"]).to_csv(
        output_dir / "r4a2_face_overlap_gram.csv"
    )

    catalog = SWaTTraceCatalog.load(swat_dir)
    swat_scales = {}
    assignment_rows = []
    for scale in ("N30", "N60"):
        plant, _ = build_stage3_plant(scale, seed=700)
        tasks, metadata, face_counts = catalog.make_tasks(plant, demand_scale=1.0)
        tasks2, metadata2, face_counts2 = catalog.make_tasks(plant, demand_scale=1.0)
        deterministic = (
            [(t.workflow_id, t.origin, float(t.data_size[0])) for t in tasks]
            == [(t.workflow_id, t.origin, float(t.data_size[0])) for t in tasks2]
            and metadata == metadata2
            and face_counts == face_counts2
        )
        max_target_error = 0.0
        max_template_signature_error = 0.0
        max_representability_error = 0.0
        max_balance_sum = 0.0
        logical_ids = set()
        logical_face_pairs = set()
        for task in tasks:
            meta = metadata[task.task_id]
            logical_ids.add(meta.logical_workflow_id)
            logical_face_pairs.add((meta.logical_workflow_id, int(meta.face_id)))
            vol = float(task.data_size[0])
            signature = canonical_face_signature(
                plant.cx, int(meta.face_id), 0.15 * vol
            )
            x_old, c_old = workflow_curl_signal(
                plant.cx, int(meta.face_id), 0.15 * vol
            )
            max_target_error = max(
                max_target_error,
                float(np.linalg.norm(signature.target - c_old)),
                float(np.linalg.norm(signature.edge_template - x_old)),
            )
            max_template_signature_error = max(
                max_template_signature_error,
                workflow_signature_residual(
                    plant.cx, signature.edge_template, signature.target
                ),
            )
            max_representability_error = max(
                max_representability_error,
                representability_residual(plant.cx, signature.target),
            )
            b = np.zeros(plant.cx.n_nodes)
            b[task.origin] -= vol

            b[int(plant.servers[0])] += vol
            max_balance_sum = max(max_balance_sum, abs(float(np.sum(b))))
        for logical_id, face_id in sorted(logical_face_pairs):
            assignment_rows.append(
                {
                    "scale": scale,
                    "logical_workflow_id": logical_id,
                    "modeled_face_id": face_id,
                    "mapping_scope": "trace activity to modeled transaction-face slot; not a SWaT communication-topology reconstruction",
                }
            )
        swat_scales[scale] = {
            "n_modeled_faces": int(plant.cx.n_faces),
            "n_emitted_tasks": int(len(tasks)),
            "logical_workflows_represented": int(len(logical_ids)),
            "all_20_logical_workflows_represented": len(logical_ids) == 20,
            "deterministic_replay": bool(deterministic),
            "max_old_new_target_error": max_target_error,
            "max_template_signature_error": max_template_signature_error,
            "max_target_representability_error": max_representability_error,
            "max_source_sink_balance_sum": max_balance_sum,
            "face_counts": face_counts,
        }
    pd.DataFrame(assignment_rows).to_csv(
        output_dir / "r4a2_swat_logical_to_modeled_face_assignment.csv", index=False
    )

    summary = {
        "stage": "R4-A2 operational workflow semantics",
        "algorithm_changed": False,
        "experiments_rerun": False,
        "semantic_contract": {
            "general_target": "c = B2.T y for an independently registered operational edge template y",
            "registered_canonical_template": "y = B2 q; c = B2.T B2 q",
            "q_meaning": "signed protocol-level control/acknowledgement transaction volume per face",
            "constraint_meaning": "preserve the oriented face-integral signature of the registered closed transaction",
            "not_claimed": [
                "packet ordering",
                "per-edge minimum traffic",
                "physical reconstruction of the SWaT communication network",
            ],
        },
        "worked_example": {
            "node_roles": {str(k): v for k, v in example.node_roles.items()},
            "B1B2_inf_norm": float(np.linalg.norm(cx.B1 @ cx.B2, ord=np.inf)),
            "face_gram": G.tolist(),
            "activation_q": _arr(example.activation),
            "target_c": _arr(example.target),
            "graph_face_signature": _arr(graph_signature),
            "graph_balance_residual": graph_balance_residual,
            "graph_signature_residual": graph_signature_residual,
            "canonical_balance_residual": canonical_balance_residual,
            "canonical_signature_residual": canonical_signature_residual,
            "minimum_norm_balance_residual": particular_balance_residual,
            "minimum_norm_signature_residual": particular_signature_residual,
            "target_representability_residual": representability_residual(cx, example.target),
            "rank_B2T": int(np.linalg.matrix_rank(cx.B2.T)),
            "rank_B2TB2": int(np.linalg.matrix_rank(G)),
            "orientation_edge_template_error": orientation_edge_error,
            "orientation_target_covariance_error": orientation_target_error,
        },
        "swat_adapter_audit": {
            "trace_role": "real chronological workflow activity and process context",
            "network_role": "modeled edge topology, transaction faces, capacities and servers",
            "attack_labels_used_for_task_generation": False,
            "scales": swat_scales,
        },
        "gates": {},
    }
    w = summary["worked_example"]
    gates = {
        "chain_complex": w["B1B2_inf_norm"] <= 1e-12,
        "graph_flow_preserves_source_sink": w["graph_balance_residual"] <= 1e-12,
        "graph_flow_violates_workflow_signature": w["graph_signature_residual"] >= 1e-3,
        "canonical_template_is_jointly_feasible": max(
            w["canonical_balance_residual"], w["canonical_signature_residual"]
        ) <= 1e-12,
        "minimum_norm_particular_is_jointly_feasible": max(
            w["minimum_norm_balance_residual"], w["minimum_norm_signature_residual"]
        ) <= 1e-10,
        "target_space_identity_supported": (
            w["rank_B2T"] == w["rank_B2TB2"]
            and w["target_representability_residual"] <= 1e-12
        ),
        "orientation_covariance": max(
            w["orientation_edge_template_error"], w["orientation_target_covariance_error"]
        ) <= 1e-12,
        "swat_adapter_target_contract": all(
            s["max_old_new_target_error"] <= 1e-12
            and s["max_template_signature_error"] <= 1e-12
            and s["max_target_representability_error"] <= 1e-12
            and s["all_20_logical_workflows_represented"]
            and s["deterministic_replay"]
            for s in swat_scales.values()
        ),
    }
    summary["gates"] = gates
    summary["all_gates_pass"] = all(gates.values())
    (output_dir / "r4a2_workflow_semantics_certificate.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    figure_path = output_dir / "r4a2_workflow_signature_example.pdf"
    _draw_example(example, figure_path)
    if figure_copy is not None:
        figure_copy.parent.mkdir(parents=True, exist_ok=True)
        figure_copy.write_bytes(figure_path.read_bytes())

    report = rf"""# HARMONIC-COOP R4-A2 Operational Workflow-Semantics Report

## Scientific disposition

This stage does not change HARMONIC-COOP, its feasible set, parameters, or any
reported experiment. It replaces an underexplained phrase - *workflow
consistency* - with a precise operational contract.

For an independently registered edge-volume transaction template $y^{{(k)}}$,
the higher-order target is

$$c^{{(k)}}=B_2^\top y^{{(k)}}.$$

The registered canonical template is $y^{{(k)}}=B_2q^{{(k)}}$, so
$c^{{(k)}}=B_2^\top B_2q^{{(k)}}$. The coefficient $q_f$ is a signed,
protocol-level control/acknowledgement transaction volume. It is fixed before
optimization. The constraint preserves the transaction's oriented face-integral
signature. It does not claim to enforce packet order or a separate minimum on
every boundary edge.

## Worked overlapping-workflow example

The example is inspired by the SWaT P4 UV relation: FIT401 activity, an edge
controller, UV401 actuation, and PLC acknowledgement form the first transaction
face. A P4/P5 coordination transaction shares one controller-actuator channel
with the first face. SWaT supplies the logical roles; the illustrated
communication topology is explicitly modeled and is not claimed to be the
physical SWaT network.

The face-overlap Gram matrix is

$$B_2^\top B_2={G.tolist()}.$$

Activating face 0 at 15% of a unit payload gives $q={_arr(example.activation)}$
and $c={_arr(example.target)}$. The off-diagonal $-0.15$ component is not an
extra hand-written penalty: it is induced by the shared edge and records the
nonlocal effect of the activated transaction on the adjacent face signature.

A graph-only shortcut delivers the same unit payload from source to server and
satisfies node balance to numerical tolerance
`{graph_balance_residual:.3e}`, but its face signature is
`{_arr(graph_signature)}` and its workflow residual is
`{graph_signature_residual:.6f}`. It therefore omits the registered
closed-transaction signature. Adding the canonical cyclic template retains the
same source-sink balance and reduces the workflow residual to
`{canonical_signature_residual:.3e}`. The independently computed Moore-Penrose
particular flow also meets both equalities, with maximum displayed residual
`{max(particular_balance_residual, particular_signature_residual):.3e}`.

## Algebraic safeguards

- `rank(B2.T) = {int(np.linalg.matrix_rank(cx.B2.T))}` and
  `rank(B2.T B2) = {int(np.linalg.matrix_rank(G))}` in the worked example.
- The target representability residual is
  `{representability_residual(cx, example.target):.3e}`.
- Reversing the reference orientation of face 0 while transforming its
  coordinate leaves the physical edge template unchanged to
  `{orientation_edge_error:.3e}` and transforms the target covariantly to
  `{orientation_target_error:.3e}`.

These checks support the general identity
$\operatorname{{im}}(B_2^\top B_2)=\operatorname{{im}}(B_2^\top)$; full column
rank of $B_2$ is not required.

## SWaT adapter-level audit

SWaT is used for chronological workflow activity and process context. It does
not supply the communication one-skeleton, capacities, servers, or face
attachments. The logical-to-modeled-face assignment is therefore released
explicitly as an audit table rather than described as a reconstruction of the
physical SWaT communication network.

- N30: {swat_scales['N30']['n_emitted_tasks']} emitted tasks; all 20 documented
  logical workflows represented; maximum target-construction error
  `{swat_scales['N30']['max_old_new_target_error']:.3e}`.
- N60: {swat_scales['N60']['n_emitted_tasks']} emitted tasks; all 20 documented
  logical workflows represented; maximum target-construction error
  `{swat_scales['N60']['max_old_new_target_error']:.3e}`.
- Replay is deterministic at both scales.
- No attack label enters task creation, target construction, placement, or
  routing.

## Gate result

All {len(gates)} registered R4-A2 semantic gates: **{'PASS' if all(gates.values()) else 'FAIL'}**.

## Remaining boundary

This stage establishes a defensible meaning for the existing face equality and
removes circular wording: topology represents a protocol-approved transaction
signature supplied before optimization. The next scientific stage must still
isolate higher-order necessity with a fixed one-skeleton and matched alternative
face attachments. That is R4-A3; it is not claimed by this certificate.
"""
    (output_dir / "R4A2_WORKFLOW_SEMANTICS_REPORT.md").write_text(report, encoding="utf-8")
    return summary


def main() -> None:
    require_registered_environment("r4a2_workflow_semantics_audit.py")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/r4a2_semantics"))
    parser.add_argument("--swat-dir", type=Path, default=Path("data/swat"))
    parser.add_argument("--figure-copy", type=Path, default=None)
    args = parser.parse_args()
    summary = run(args.output_dir, args.swat_dir, args.figure_copy)
    print(json.dumps({"all_gates_pass": summary["all_gates_pass"], "gates": summary["gates"]}, indent=2))
    if not summary["all_gates_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

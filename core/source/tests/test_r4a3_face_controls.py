from pathlib import Path
import json

import numpy as np
import pandas as pd

from harmonic_coop import DynamicHarmonicOffloadingEngine, harmonic_basis
from stage3_configs import engine_kwargs
from r4a3_face_controls import _condition

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "r4a3_face_controls"


def _run_beta0(method: str):
    plant, tasks, *_ = _condition(777, "beta0")
    H = harmonic_basis(plant.cx)
    eng = DynamicHarmonicOffloadingEngine(
        plant,
        solver_mode=method,
        precomputed_harmonic=H,
        timeline_mode="execution_only",
        particular_screened_placement=(method == "harmonic"),
        search_solver_tol=1e-3,
        final_solver_tol=2e-5,
        rng_seed=777,
        **engine_kwargs(),
    )
    return eng.run(tasks)


def test_beta0_harmonic_executes_exact_particular_contract():
    p = _run_beta0("particular")
    h = _run_beta0("harmonic")
    assert [b.placement for b in p] == [b.placement for b in h]
    for bp, bh in zip(p, h):
        assert np.array_equal(
            np.vstack([d.commodity_flow for d in bp.decisions]),
            np.vstack([d.commodity_flow for d in bh.decisions]),
        )
        assert np.array_equal(
            np.asarray([d.execution_latency for d in bp.decisions]),
            np.asarray([d.execution_latency for d in bh.decisions]),
        )


def test_label_permutation_keeps_exact_B2_and_harmonic_space():
    reg, *_ = _condition(500, "registered_beta5")
    lab, *_ = _condition(500, "label_permuted_beta5")
    Hr, Hl = harmonic_basis(reg.cx), harmonic_basis(lab.cx)
    assert np.array_equal(reg.cx.B1, lab.cx.B1)
    assert np.array_equal(reg.cx.B2, lab.cx.B2)
    assert Hr.beta_1 == Hl.beta_1 == 5
    assert np.allclose(Hr.H @ Hr.H.T, Hl.H @ Hl.H.T, rtol=0, atol=1e-12)


def test_rotated_attachment_matches_rank_beta_gram_and_incidence():
    reg, *_ = _condition(500, "registered_beta5")
    rot, *_ = _condition(500, "rotated_beta5")
    assert np.array_equal(reg.cx.B1, rot.cx.B1)
    assert reg.cx.n_faces == rot.cx.n_faces == 15
    assert np.linalg.matrix_rank(reg.cx.B2) == np.linalg.matrix_rank(rot.cx.B2) == 15
    assert harmonic_basis(reg.cx).beta_1 == harmonic_basis(rot.cx).beta_1 == 5
    assert sorted(map(len, reg.cx.faces)) == sorted(map(len, rot.cx.faces))
    assert np.array_equal(reg.cx.B2[:, :4].T @ reg.cx.B2[:, :4], rot.cx.B2[:, :4].T @ rot.cx.B2[:, :4])
    assert sorted(np.sum(np.abs(reg.cx.B2) > 0, axis=1).tolist()) == sorted(np.sum(np.abs(rot.cx.B2) > 0, axis=1).tolist())


def test_r4a3_confirmatory_coverage_and_pairing():
    runs = pd.read_csv(RESULTS / "r4a3_runs.csv")
    decisions = pd.read_csv(RESULTS / "r4a3_decisions.csv")
    assert len(runs) == 360
    assert len(decisions) == 6480
    assert set(runs.seed) == set(range(500, 530))
    assert set(runs.status) == {"ok"}
    assert not runs.duplicated(["condition", "method", "seed"]).any()
    assert not decisions.duplicated(["condition", "method", "seed", "task_id"]).any()
    assert runs.config_hash.nunique() == 1
    assert runs.release_hash.nunique() == 1


def test_r4a3_internal_feasibility_and_registered_semantics():
    runs = pd.read_csv(RESULTS / "r4a3_runs.csv")
    dec = pd.read_csv(RESULTS / "r4a3_decisions.csv")
    assert int(runs.capacity_violations.sum()) == 0
    assert int(runs.workflow_violations.sum()) == 0
    registered = dec[dec.condition == "registered_beta5"]
    assert float(registered.registered_intended_residual.max()) <= 2e-6


def test_r4a3_mismatched_attachments_change_routes_and_fail_registered_signature():
    dec = pd.read_csv(RESULTS / "r4a3_decisions.csv")
    reg = dec[(dec.condition == "registered_beta5") & (dec.method == "harmonic")].set_index(["seed", "task_id"]).sort_index()
    for condition in ("label_permuted_beta5", "rotated_beta5"):
        alt = dec[(dec.condition == condition) & (dec.method == "harmonic")].set_index(["seed", "task_id"]).sort_index()
        assert reg.index.equals(alt.index)
        assert float(np.mean(reg.flow_hash.to_numpy() != alt.flow_hash.to_numpy())) >= 0.50
        assert float(np.mean(alt.registered_intended_residual.to_numpy(float) > 2e-6)) >= 0.80
        assert float(np.max(alt.applied_workflow_residual.to_numpy(float))) <= 2e-6


def test_r4a3_beta_ladder_and_zero_collapse_gates():
    analysis = json.loads((RESULTS / "r4a3_analysis.json").read_text())
    collapse = analysis["betti_ladder"]["0"]["task_level_collapse"]
    assert collapse == {
        "server_differences": 0,
        "flow_hash_differences": 0,
        "max_execution_latency_difference": 0.0,
    }
    net = {int(b): analysis["betti_ladder"][b]["execution_mean_network_delay"]["mean"] for b in ("5", "10", "15")}
    assert sum(x < 0 for x in net.values()) >= 2
    assert net[15] < net[5]


def test_r4a3_all_precommitted_gates_pass():
    analysis = json.loads((RESULTS / "r4a3_analysis.json").read_text())
    assert analysis["gates"]["all_pass"] is True
    assert all(v is True for k, v in analysis["gates"].items() if k != "all_pass")

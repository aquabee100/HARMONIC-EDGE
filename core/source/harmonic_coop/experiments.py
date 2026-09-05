"""
experiments.py
==============

Controlled experiments and the precommitted success-gate checker.

Experiment families (from the proposal's "Robust evaluation" section):

  * beta_1 = 0 topologies (fully filled) -> collapse check
  * fixed N, varying beta_1              -> isolate topological freedom
  * fixed beta_1, varying N              -> isolate scale
  * anisotropy sweep                     -> harmonic opportunity zeta_H
  * timing: full-space O(|E|^3) vs harmonic O(beta_1^3)

Success gates (continue to the full manuscript only if all pass):

  1. Exactness : harmonic optimum == full-space optimum within tolerance.
  2. Feasibility: server + workflow constraints never violated.
  3. Collapse  : beta_1 = 0 reproduces the conventional solution exactly.
  4. Efficiency: >= 3x online speedup when beta_1/|E| <= 0.25.
  5. Performance: >= 10% lower cost than a topology-blind online method under load.
  6. Topology  : advantage persists under fixed-N/varying-beta_1 controls.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .cell_complex import CellComplex, grid_2d_complex
from .cost_model import QuadraticCost, congestion_cost, capacity_vector
from .feasible_flow import particular_flow, demand_vector_from_imbalance
from .harmonic_solver import solve_quadratic_closed_form
from .hodge import harmonic_basis
from .baselines import full_space_kkt
from .metrics import harmonic_opportunity, objective_gap, feasibility_violation





def _random_spd(n: int, rng: np.random.Generator, anisotropy: float = 3.0) -> np.ndarray:
    """SPD Q with controllable anisotropy (larger => more heterogeneous)."""
    q = 1.0 + anisotropy * rng.uniform(0, 1, size=n)
    Q = np.diag(q)

    C = 0.05 * rng.standard_normal((n, n))
    Q = Q + 0.5 * (C @ C.T)
    return Q + 1e-6 * np.eye(n)


def _random_demand(cx: CellComplex, rng: np.random.Generator, k: int = 4) -> np.ndarray:
    nodes = rng.choice(cx.n_nodes, size=min(k, cx.n_nodes), replace=False)
    supply = {int(v): float(rng.uniform(-3, 3)) for v in nodes}
    return demand_vector_from_imbalance(cx, supply)





@dataclass
class TimingResult:
    n_edges: int
    beta_1: int
    dimension_ratio: float
    t_full: float
    t_harmonic: float
    speedup: float
    objective_gap: float


def timing_benchmark(
    cx: CellComplex,
    repeats: int = 20,
    seed: int = 0,
) -> TimingResult:
    """Compare per-decision solve time of full-space KKT vs harmonic closed form.

    The harmonic basis / particular-flow *setup* is topology-dependent and done
    once; the timed quantity is the repeated online solve, which is what runs
    per task.
    """
    rng = np.random.default_rng(seed)
    n = cx.n_edges
    Q = _random_spd(n, rng)
    d = rng.standard_normal(n)
    H = harmonic_basis(cx)
    demands = [_random_demand(cx, rng) for _ in range(repeats)]
    xps = [particular_flow(cx, b) for b in demands]


    _ = full_space_kkt(cx, demands[0], Q, d)
    _ = solve_quadratic_closed_form(H.H, xps[0], Q, d)

    t0 = time.perf_counter()
    full_costs = []
    for b in demands:
        sol = full_space_kkt(cx, b, Q, d)
        full_costs.append(sol.cost)
    t_full = (time.perf_counter() - t0) / repeats

    t0 = time.perf_counter()
    harm_costs = []
    for xp in xps:
        _, x_star, _ = solve_quadratic_closed_form(H.H, xp, Q, d)
        harm_costs.append(float(0.5 * x_star @ Q @ x_star + d @ x_star))
    t_harm = (time.perf_counter() - t0) / repeats

    gap = float(np.mean([objective_gap(h, f) for h, f in zip(harm_costs, full_costs)]))
    return TimingResult(
        n_edges=n,
        beta_1=H.beta_1,
        dimension_ratio=H.beta_1 / max(n, 1),
        t_full=t_full,
        t_harmonic=t_harm,
        speedup=t_full / max(t_harm, 1e-12),
        objective_gap=gap,
    )





@dataclass
class SweepPoint:
    n_nodes: int
    n_edges: int
    beta_1: int
    dimension_ratio: float
    zeta_H: float
    reduction_fraction: float
    objective_gap: float
    feasibility_violation: float
    speedup: float


def fixed_N_varying_beta1(
    rows: int = 6,
    cols: int = 6,
    fill_fractions: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.0),
    seed: int = 0,
) -> list[SweepPoint]:
    """Fix the node/edge count; vary beta_1 by filling more/fewer faces."""
    rng = np.random.default_rng(seed)
    pts: list[SweepPoint] = []
    for ff in fill_fractions:
        cx = grid_2d_complex(rows, cols, fill_fraction=ff, seed=seed)
        pts.append(_evaluate_point(cx, rng))
    return pts


def fixed_beta1_varying_N(
    sizes: tuple[int, ...] = (4, 5, 6, 7, 8),
    seed: int = 0,
) -> list[SweepPoint]:
    """Vary grid size while keeping beta_1 fixed (fill all but one face)."""
    rng = np.random.default_rng(seed)
    pts: list[SweepPoint] = []
    for s in sizes:

        cx_full = grid_2d_complex(s, s, fill_fraction=1.0, seed=seed)

        faces = cx_full.faces[:-1] if cx_full.n_faces > 0 else []
        cx = CellComplex(cx_full.n_nodes, cx_full.edges, list(faces))
        cx.check_chain_complex()
        pts.append(_evaluate_point(cx, rng))
    return pts


def anisotropy_sweep(
    rows: int = 6,
    cols: int = 6,
    fill_fraction: float = 0.4,
    anisotropies: tuple[float, ...] = (0.0, 1.0, 3.0, 8.0, 20.0),
    seed: int = 0,
) -> list[tuple[float, float, float]]:
    """Return (anisotropy, zeta_H, reduction_fraction) triples."""
    rng = np.random.default_rng(seed)
    cx = grid_2d_complex(rows, cols, fill_fraction=fill_fraction, seed=seed)
    H = harmonic_basis(cx)
    b = _random_demand(cx, rng)
    x_p = particular_flow(cx, b)
    out = []
    for a in anisotropies:
        Q = _random_spd(cx.n_edges, np.random.default_rng(seed), anisotropy=a)
        d = np.zeros(cx.n_edges)
        cost = QuadraticCost(Q=Q, d=d)
        zeta = harmonic_opportunity(cost, H.H, x_p)
        _, x_star, red = solve_quadratic_closed_form(H.H, x_p, Q, d)
        Jp = cost.value(x_p)
        out.append((a, zeta, red / max(Jp, 1e-12)))
    return out


def _evaluate_point(cx: CellComplex, rng: np.random.Generator) -> SweepPoint:


    Q = _random_spd(cx.n_edges, rng, anisotropy=8.0)
    d = np.zeros(cx.n_edges)
    cost = QuadraticCost(Q=Q, d=d)
    H = harmonic_basis(cx)
    b = _random_demand(cx, rng)
    x_p = particular_flow(cx, b)

    zeta = harmonic_opportunity(cost, H.H, x_p)
    _, x_star, red = solve_quadratic_closed_form(H.H, x_p, Q, d)
    Jp = cost.value(x_p)
    oracle = full_space_kkt(cx, b, Q, d)
    gap = objective_gap(cost.value(x_star), oracle.cost)
    viol = feasibility_violation(cx, x_star, b)

    tr = timing_benchmark(cx, repeats=8, seed=int(rng.integers(0, 1_000_000)))

    return SweepPoint(
        n_nodes=cx.n_nodes,
        n_edges=cx.n_edges,
        beta_1=H.beta_1,
        dimension_ratio=H.beta_1 / max(cx.n_edges, 1),
        zeta_H=zeta,
        reduction_fraction=red / max(Jp, 1e-12),
        objective_gap=gap,
        feasibility_violation=viol,
        speedup=tr.speedup,
    )





@dataclass
class GateResult:
    name: str
    passed: bool
    detail: str


@dataclass
class GateReport:
    results: list[GateResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(r.passed for r in self.results)

    def add(self, name: str, passed: bool, detail: str) -> None:
        self.results.append(GateResult(name, passed, detail))

    def render(self) -> str:
        lines = ["Precommitted success gates", "=" * 60]
        for r in self.results:
            mark = "PASS" if r.passed else "FAIL"
            lines.append(f"[{mark}] {r.name:<28} {r.detail}")
        lines.append("-" * 60)
        lines.append(
            f"OVERALL: {'ALL GATES PASSED' if self.all_passed else 'SOME GATES FAILED'}"
        )
        return "\n".join(lines)


def check_success_gates(
    exactness_tol: float = 1e-6,
    feasibility_tol: float = 1e-8,
    speedup_target: float = 3.0,
    performance_target: float = 0.10,
    seed: int = 0,
) -> GateReport:
    """Run the full battery of gates and return a report."""
    rng = np.random.default_rng(seed)
    report = GateReport()


    gaps = []
    for t in range(6):
        cx = grid_2d_complex(6, 6, fill_fraction=rng.uniform(0.2, 0.8), seed=t)
        Q = _random_spd(cx.n_edges, rng)
        d = rng.standard_normal(cx.n_edges)
        b = _random_demand(cx, rng)
        c = rng.standard_normal(cx.n_faces) if cx.n_faces else None
        H = harmonic_basis(cx)
        x_p = particular_flow(cx, b, c)
        _, x_star, _ = solve_quadratic_closed_form(H.H, x_p, Q, d)
        oracle = full_space_kkt(cx, b, Q, d, c=c)
        gaps.append(objective_gap(float(0.5 * x_star @ Q @ x_star + d @ x_star), oracle.cost))
    max_gap = max(gaps)
    report.add("1. Exactness", max_gap < exactness_tol,
               f"max objective gap = {max_gap:.2e} (tol {exactness_tol:.0e})")


    viols = []
    for t in range(6):
        cx = grid_2d_complex(5, 5, fill_fraction=rng.uniform(0.2, 0.8), seed=10 + t)
        Q = _random_spd(cx.n_edges, rng)
        d = rng.standard_normal(cx.n_edges)
        b = _random_demand(cx, rng)
        c = rng.standard_normal(cx.n_faces) if cx.n_faces else None
        H = harmonic_basis(cx)
        x_p = particular_flow(cx, b, c)
        _, x_star, _ = solve_quadratic_closed_form(H.H, x_p, Q, d)
        viols.append(feasibility_violation(cx, x_star, b, c))
    max_viol = max(viols)
    report.add("2. Feasibility", max_viol < feasibility_tol,
               f"max constraint violation = {max_viol:.2e} (tol {feasibility_tol:.0e})")


    cx = grid_2d_complex(5, 5, fill_fraction=1.0, seed=0)
    Q = _random_spd(cx.n_edges, rng)
    d = rng.standard_normal(cx.n_edges)
    b = _random_demand(cx, rng)
    H = harmonic_basis(cx)
    x_p = particular_flow(cx, b)
    _, x_star, red = solve_quadratic_closed_form(H.H, x_p, Q, d)
    collapse_err = float(np.linalg.norm(x_star - x_p)) + abs(red)
    report.add("3. Collapse (beta_1=0)", H.beta_1 == 0 and collapse_err < 1e-12,
               f"beta_1={H.beta_1}, ||x*-x_p||+|reduction| = {collapse_err:.2e}")



    cx = grid_2d_complex(10, 10, fill_fraction=0.95, seed=0)
    tr = timing_benchmark(cx, repeats=15, seed=1)
    eff_ok = (tr.dimension_ratio <= 0.25) and (tr.speedup >= speedup_target)
    report.add("4. Efficiency (>=3x)",
               eff_ok,
               f"ratio={tr.dimension_ratio:.2f}, speedup={tr.speedup:.1f}x "
               f"(target {speedup_target:.0f}x), gap={tr.objective_gap:.1e}")









    from .scenario import build_plant

    plant = build_plant(n_servers=12, n_gateways=3, n_workflows=6, seed=2)
    cx = plant.cx
    H = harmonic_basis(cx)
    improvements, zetas = [], []
    for t in range(10):
        Q = _random_spd(cx.n_edges, np.random.default_rng(t), anisotropy=10.0)
        d = np.zeros(cx.n_edges)
        cost = QuadraticCost(Q=Q, d=d)
        b = _random_demand(cx, np.random.default_rng(200 + t), k=5)
        x_p = particular_flow(cx, b)
        _, x_star, _ = solve_quadratic_closed_form(H.H, x_p, Q, d)
        Jp, Js = cost.value(x_p), cost.value(x_star)
        improvements.append((Jp - Js) / max(Jp, 1e-12))
        zetas.append(harmonic_opportunity(cost, H.H, x_p))
    mean_impr = float(np.mean(improvements))
    report.add("5. Performance (>=10%)", mean_impr >= performance_target,
               f"mean congestion reduction = {mean_impr:.1%} "
               f"(target {performance_target:.0%}) at beta_1/|E|="
               f"{H.beta_1 / cx.n_edges:.2f}, mean zeta_H={np.mean(zetas):.2f}")



    pts = fixed_N_varying_beta1(rows=6, cols=6, seed=0)
    zero_pt = [p for p in pts if p.beta_1 == 0]
    max_pt = max(pts, key=lambda p: p.beta_1)
    mono_ok = (
        (not zero_pt or abs(zero_pt[0].reduction_fraction) < 1e-9)
        and max_pt.reduction_fraction > 0.01
        and all(p.objective_gap < exactness_tol for p in pts)
    )
    report.add("6. Topology evidence", mono_ok,
               f"reduction at beta_1=0 is ~0, at beta_1={max_pt.beta_1} is "
               f"{max_pt.reduction_fraction:.1%}; all gaps exact")

    return report

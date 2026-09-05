from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import platform
import threading
import time
from time import perf_counter
from typing import Callable

import numpy as np
import psutil

from harmonic_coop.cell_complex import CellComplex
from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine, summarise_dynamic_run
from harmonic_coop.feasible_flow import ParticularFlowOperator
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.multicommodity import (
    CommodityDemand,
    MultiCommodityCost,
    commodity_from_source_sink,
    equality_violation,
    generic_stacked_nullspace,
    particular_flows,
    solve_multicommodity_full_reference,
    solve_multicommodity_generic_nullspace,
    solve_multicommodity_harmonic,
)
from harmonic_coop.published_baselines import PublishedBaselineEngine
from stage3_configs import engine_kwargs
from topology_controls import build_control_plant, generate_control_tasks
from harmonic_coop.registered_environment import require_registered_environment


@dataclass(frozen=True)
class ScaleSpec:
    name: str
    rows: int
    cols: int
    beta_1: int
    K: int
    seeds: tuple[int, ...]
    full_reference: bool = True

    @property
    def n_nodes(self) -> int:
        return self.rows * self.cols


SCALING_SPECS = (
    ScaleSpec("G30", 5, 6, 5, 3, tuple(range(600, 603))),
    ScaleSpec("G60", 6, 10, 8, 3, tuple(range(600, 603))),
    ScaleSpec("G100", 10, 10, 8, 3, tuple(range(600, 602))),
    ScaleSpec("G144", 12, 12, 10, 2, tuple(range(600, 602))),
    ScaleSpec("G60_K2", 6, 10, 8, 2, (605,)),
    ScaleSpec("G60_K4", 6, 10, 8, 4, (605,)),
    ScaleSpec("G60_K6", 6, 10, 8, 6, (605,), full_reference=False),
    ScaleSpec("G225", 15, 15, 12, 4, tuple(range(600, 603)), full_reference=False),
)

DYNAMIC_REGISTRY = {
    "N30": tuple(range(620, 628)),
    "N60": tuple(range(620, 625)),
}
DYNAMIC_METHODS = (
    "particular",
    "harmonic_coop",
    "cec_graph_relaxation",
    "cec_workflow_nullspace",
    "cec_workflow_repair",
)


class PeakRSSSampler:
    def __init__(self, interval_s: float = 0.001) -> None:
        self.interval_s = interval_s
        self.proc = psutil.Process(os.getpid())
        self.start_rss = 0
        self.peak_rss = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        while not self._stop.is_set():
            try:
                self.peak_rss = max(self.peak_rss, int(self.proc.memory_info().rss))
            except psutil.Error:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "PeakRSSSampler":
        gc.collect()
        self.start_rss = int(self.proc.memory_info().rss)
        self.peak_rss = self.start_rss
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        try:
            self.peak_rss = max(self.peak_rss, int(self.proc.memory_info().rss))
        except psutil.Error:
            pass

    @property
    def delta_bytes(self) -> int:
        return max(self.peak_rss - self.start_rss, 0)


def _grid(rows: int, cols: int) -> tuple[list[tuple[int, int]], list[tuple[int, ...]]]:
    def nid(r: int, c: int) -> int:
        return r * cols + c

    edges: list[tuple[int, int]] = []
    cells: list[tuple[int, ...]] = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append((nid(r, c), nid(r, c + 1)))
            if r + 1 < rows:
                edges.append((nid(r, c), nid(r + 1, c)))
    for r in range(rows - 1):
        for c in range(cols - 1):
            cells.append((nid(r, c), nid(r, c + 1), nid(r + 1, c + 1), nid(r + 1, c)))
    return edges, cells


def build_scaling_complex(spec: ScaleSpec, seed: int) -> CellComplex:
    edges, cells = _grid(spec.rows, spec.cols)
    cycle_rank = len(cells)
    if not (0 <= spec.beta_1 < cycle_rank):
        raise ValueError("invalid beta_1")
    rng = np.random.default_rng(44_000 + seed + 13 * spec.n_nodes)
    order = [int(i) for i in rng.permutation(len(cells))]
    n_faces = cycle_rank - spec.beta_1
    cx = CellComplex(spec.n_nodes, edges, [cells[i] for i in order[:n_faces]])
    cx.check_chain_complex()
    beta = harmonic_basis(cx).beta_1
    if beta != spec.beta_1:
        raise AssertionError(f"requested beta={spec.beta_1}, got {beta}")
    return cx


def build_problem(spec: ScaleSpec, seed: int):
    cx = build_scaling_complex(spec, seed)
    rng = np.random.default_rng(45_000 + seed + 17 * spec.n_nodes + 31 * spec.K)
    commodities: list[CommodityDemand] = []
    for k in range(spec.K):
        source = int(rng.integers(0, cx.n_nodes))
        sink = int(rng.integers(0, cx.n_nodes - 1))
        if sink >= source:
            sink += 1
        volume = float(rng.uniform(0.4, 1.0))
        face = int(k % min(4, cx.n_faces)) if cx.n_faces else None
        commodities.append(
            commodity_from_source_sink(
                cx,
                source=source,
                sink=sink,
                volume=volume,
                workflow_face=face,
                workflow_magnitude=0.12 * volume,
                name=f"commodity-{k}",
            )
        )
    X_p = particular_flows(cx, commodities)
    exact_load = np.sum(np.abs(X_p), axis=0)
    capacity = np.maximum(2.50 * exact_load, 0.50)
    q = 1.0 / np.maximum(capacity, 0.1)
    d = rng.uniform(0.01, 0.10, size=cx.n_edges)
    commodity_linear = rng.uniform(0.0, 0.03, size=(spec.K, cx.n_edges))
    cost = MultiCommodityCost(
        q=q,
        d=d,
        smooth_eps=1e-5,
        commodity_ridge=1e-8,
        commodity_linear=commodity_linear,
    )
    return cx, commodities, cost, capacity, X_p


def measured_call(fn: Callable[[], object]):
    with PeakRSSSampler() as mem:
        t0 = perf_counter()
        out = fn()
        elapsed = perf_counter() - t0
    return out, elapsed, mem.delta_bytes


def run_scaling_case(spec: ScaleSpec, seed: int) -> dict:
    cx, commodities, cost, capacity, X_p = build_problem(spec, seed)

    Hs, harmonic_basis_s, harmonic_basis_mem = measured_call(lambda: harmonic_basis(cx))
    N, generic_basis_s, generic_basis_mem = measured_call(lambda: generic_stacked_nullspace(cx))
    pop, pinv_s, pinv_mem = measured_call(lambda: ParticularFlowOperator.from_complex(cx))

    bs = np.vstack([np.asarray(c.b, float) for c in commodities])
    cs = np.vstack([np.asarray(c.c, float) for c in commodities]) if cx.n_faces else None
    X_p_fast = pop.solve_many(bs, cs)
    particular_gap = float(np.linalg.norm(X_p_fast - X_p))

    projector_gap = float(np.linalg.norm(Hs.H @ Hs.H.T - N @ N.T, ord="fro"))

    reduced, reduced_total_s, reduced_mem = measured_call(
        lambda: solve_multicommodity_harmonic(
            cx, commodities, cost, capacity,
            harmonic=Hs, X_p=X_p, max_iter=600, tol=1e-6,
        )
    )
    generic, generic_total_s, generic_mem = measured_call(
        lambda: solve_multicommodity_generic_nullspace(
            cx, commodities, cost, capacity,
            N=N, X_p=X_p, max_iter=600, tol=1e-6,
        )
    )

    row = {
        "scale": spec.name,
        "seed": seed,
        "n_nodes": cx.n_nodes,
        "n_edges": cx.n_edges,
        "n_faces": cx.n_faces,
        "beta_1": Hs.beta_1,
        "K": spec.K,
        "reduced_dimension": spec.K * Hs.beta_1,
        "full_dimension": spec.K * cx.n_edges,
        "dimension_ratio": (spec.K * Hs.beta_1) / max(spec.K * cx.n_edges, 1),
        "harmonic_basis_s": harmonic_basis_s,
        "generic_basis_s": generic_basis_s,
        "pinv_operator_s": pinv_s,
        "harmonic_basis_peak_rss_bytes": harmonic_basis_mem,
        "generic_basis_peak_rss_bytes": generic_basis_mem,
        "pinv_peak_rss_bytes": pinv_mem,
        "projector_gap_fro": projector_gap,
        "particular_operator_gap_l2": particular_gap,
        "reduced_success": int(reduced.success),
        "reduced_objective": reduced.objective,
        "reduced_solve_s": reduced.solve_time_s,
        "reduced_total_measured_s": reduced_total_s,
        "reduced_iterations": reduced.iterations,
        "reduced_peak_rss_bytes": reduced_mem,
        "reduced_capacity_violation": reduced.capacity_violation,
        "reduced_equality_violation": reduced.equality_violation,
        "generic_success": int(generic.success),
        "generic_objective": generic.objective,
        "generic_solve_s": generic.solve_time_s,
        "generic_total_measured_s": generic_total_s,
        "generic_iterations": generic.iterations,
        "generic_peak_rss_bytes": generic_mem,
        "generic_capacity_violation": generic.capacity_violation,
        "generic_equality_violation": generic.equality_violation,
        "harmonic_generic_relative_gap": abs(reduced.objective - generic.objective) / max(abs(reduced.objective), 1e-12),
        "harmonic_generic_flow_gap_l2": float(np.linalg.norm(reduced.X - generic.X)),
        "full_reference_requested": int(spec.full_reference),
    }

    if spec.full_reference:
        full, full_total_s, full_mem = measured_call(
            lambda: solve_multicommodity_full_reference(
                cx, commodities, cost, capacity,
                X0=X_p, max_iter=700, tol=1e-6,
            )
        )
        denom = max(abs(full.objective), 1e-12)
        row.update({
            "full_success": int(full.success),
            "full_objective": full.objective,
            "full_solve_s": full.solve_time_s,
            "full_total_measured_s": full_total_s,
            "full_iterations": full.iterations,
            "full_peak_rss_bytes": full_mem,
            "full_capacity_violation": full.capacity_violation,
            "full_equality_violation": full.equality_violation,
            "reduced_full_relative_gap": abs(reduced.objective - full.objective) / denom,
            "reduced_full_flow_gap_l2": float(np.linalg.norm(reduced.X - full.X)),
            "full_reduced_solve_ratio": full.solve_time_s / max(reduced.solve_time_s, 1e-12),
            "full_reduced_total_ratio": full_total_s / max(reduced_total_s, 1e-12),
        })
    else:
        row.update({
            "full_success": "",
            "full_objective": "",
            "full_solve_s": "",
            "full_total_measured_s": "",
            "full_iterations": "",
            "full_peak_rss_bytes": "",
            "full_capacity_violation": "",
            "full_equality_violation": "",
            "reduced_full_relative_gap": "",
            "reduced_full_flow_gap_l2": "",
            "full_reduced_solve_ratio": "",
            "full_reduced_total_ratio": "",
        })
    return row


def run_dynamic_case(scale: str, seed: int, method: str) -> dict:
    plant, _ = build_control_plant(scale, seed, 5, "operational")
    tasks = generate_control_tasks(plant, scale, seed)
    kwargs = engine_kwargs().copy()
    kwargs["timeline_mode"] = "execution_only"

    if method == "harmonic_coop":
        engine = DynamicHarmonicOffloadingEngine(
            plant,
            solver_mode="harmonic",
            rng_seed=seed,
            precomputed_harmonic=harmonic_basis(plant.cx),
            particular_screened_placement=True,
            pairwise_refinement=True,
            max_pairwise_passes=2,
            **kwargs,
        )
    elif method == "particular":
        engine = DynamicHarmonicOffloadingEngine(
            plant,
            solver_mode="particular",
            rng_seed=seed,
            precomputed_harmonic=harmonic_basis(plant.cx),
            pairwise_refinement=True,
            max_pairwise_passes=2,
            **kwargs,
        )
    elif method == "cec_graph_relaxation":
        engine = PublishedBaselineEngine(
            plant,
            published_mode="cec_ca_matched",
            rng_seed=seed,
            **kwargs,
        )
    elif method == "cec_workflow_nullspace":
        engine = PublishedBaselineEngine(
            plant,
            published_mode="cec_workflow_nullspace",
            rng_seed=seed,
            **kwargs,
        )
    elif method == "cec_workflow_repair":
        engine = PublishedBaselineEngine(
            plant,
            published_mode="cec_workflow_repair",
            rng_seed=seed,
            **kwargs,
        )
    else:
        raise ValueError(method)

    t0 = perf_counter()
    batches = engine.run(tasks)
    elapsed = perf_counter() - t0
    metrics = summarise_dynamic_run(batches, plant)
    return {
        "scale": scale,
        "seed": seed,
        "method": method,
        "n_tasks": metrics.n_tasks,
        "deadline_miss_rate": metrics.deadline_miss_rate,
        "p95_latency": metrics.p95_latency,
        "mean_latency": metrics.mean_latency,
        "mean_network_delay": metrics.mean_network_delay,
        "total_routing_objective": metrics.total_routing_objective,
        "total_realised_objective": float(sum(b.realised_objective for b in batches)),
        "mean_decision_time_ms": metrics.mean_decision_time_ms,
        "mean_routing_solve_time_ms": metrics.mean_routing_solve_time_ms,
        "capacity_violations": metrics.capacity_violations,
        "workflow_violations": metrics.workflow_violations,
        "elapsed_s": elapsed,
        "beta_1": metrics.beta_1,
        "mean_reduced_dimension": metrics.mean_reduced_dimension,
        "mean_full_dimension": metrics.mean_full_dimension,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    require_registered_environment("r4a4_strong_baselines_scaling.py")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/r4a4"))
    parser.add_argument("--skip-scaling", action="store_true")
    parser.add_argument("--skip-dynamic", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    scaling_rows: list[dict] = []
    if not args.skip_scaling:
        for spec in SCALING_SPECS:
            for seed in spec.seeds:
                print(f"[scaling] {spec.name} seed={seed} E? K={spec.K}", flush=True)
                row = run_scaling_case(spec, seed)
                scaling_rows.append(row)
                write_csv(args.output / "r4a4_scaling.csv", scaling_rows)
                print(
                    f"  E={row['n_edges']} beta={row['beta_1']} "
                    f"red={row['reduced_solve_s']:.4f}s "
                    f"full={row['full_solve_s']}",
                    flush=True,
                )

    dynamic_rows: list[dict] = []
    if not args.skip_dynamic:
        for scale, seeds in DYNAMIC_REGISTRY.items():
            for seed in seeds:
                for method in DYNAMIC_METHODS:
                    print(f"[dynamic] {scale} seed={seed} method={method}", flush=True)
                    row = run_dynamic_case(scale, seed, method)
                    dynamic_rows.append(row)
                    write_csv(args.output / "r4a4_dynamic_baselines.csv", dynamic_rows)
                    print(
                        f"  miss={row['deadline_miss_rate']:.4f} "
                        f"p95={row['p95_latency']:.4f} "
                        f"wf={row['workflow_violations']} "
                        f"time={row['mean_decision_time_ms']:.2f}ms",
                        flush=True,
                    )

    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scaling_specs": [asdict(s) for s in SCALING_SPECS],
        "dynamic_registry": {k: list(v) for k, v in DYNAMIC_REGISTRY.items()},
        "dynamic_methods": list(DYNAMIC_METHODS),
        "memory_note": "Peak RSS delta is sampled process RSS and is environment-dependent; it is not a solver-internal allocation certificate.",
    }
    (args.output / "r4a4_environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

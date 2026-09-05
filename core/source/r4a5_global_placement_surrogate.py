from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

from harmonic_coop.cell_complex import CellComplex
from harmonic_coop.dynamic_offloading import DynamicHarmonicOffloadingEngine
from harmonic_coop.hodge import harmonic_basis
from harmonic_coop.scenario import Plant, Task
from harmonic_coop.registered_environment import require_registered_environment


@dataclass(frozen=True)
class SmallSpec:
    name: str
    rows: int
    cols: int
    beta_1: int
    K: int
    seeds: tuple[int, ...]


PLACEMENT_SPECS = (
    SmallSpec("S9", 3, 3, 1, 2, tuple(range(700, 730))),
    SmallSpec("S12", 3, 4, 2, 3, tuple(range(700, 720))),
)
PLACEMENT_REGIMES = ("nominal", "tight_loaded")
SURROGATE_SPEC = SmallSpec("S9", 3, 3, 1, 2, tuple(range(800, 820)))
SURROGATE_REGIMES = ("nominal", "tight")
SURROGATE_DE_AUDIT_SEEDS = frozenset({800, 804, 809, 814, 819})


@dataclass
class PlacementRecord:
    placement: tuple[int, ...]
    objective: float
    misses: int
    p95_latency: float
    mean_latency: float
    routing_objective: float
    capacity_violation: float
    equality_violation: float


def _grid(rows: int, cols: int) -> tuple[list[tuple[int, int]], list[tuple[int, ...]]]:
    def node(r: int, c: int) -> int:
        return r * cols + c

    edges: list[tuple[int, int]] = []
    faces: list[tuple[int, ...]] = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append((node(r, c), node(r, c + 1)))
            if r + 1 < rows:
                edges.append((node(r, c), node(r + 1, c)))
    for r in range(rows - 1):
        for c in range(cols - 1):
            faces.append((node(r, c), node(r, c + 1), node(r + 1, c + 1), node(r + 1, c)))
    return edges, faces


def _regime_parameters(regime: str) -> tuple[float, bool]:
    if regime == "nominal":
        return 1.0, False
    if regime == "tight":
        return 0.67, False
    if regime == "tight_loaded":
        return 0.78, True
    raise ValueError(regime)


def build_small_instance(spec: SmallSpec, seed: int, regime: str) -> tuple[Plant, list[Task], dict, np.ndarray, np.ndarray]:
    edges, all_faces = _grid(spec.rows, spec.cols)
    n_faces = len(all_faces) - spec.beta_1
    if n_faces < spec.K:
        raise ValueError("not enough operational faces for registered tasks")
    cx = CellComplex(spec.rows * spec.cols, edges, all_faces[:n_faces])
    cx.check_chain_complex()
    Hs = harmonic_basis(cx)
    if Hs.beta_1 != spec.beta_1:
        raise AssertionError(f"requested beta={spec.beta_1}, got {Hs.beta_1}")

    rng = np.random.default_rng(91_000 + seed + 101 * spec.rows + 17 * spec.K)
    servers = [spec.cols - 1, (spec.rows - 1) * spec.cols, spec.rows * spec.cols - 1]
    gateways = [v for v in range(cx.n_nodes) if v not in servers]
    speed = np.full(cx.n_nodes, 0.40)
    speed[servers] = rng.uniform(0.95, 1.85, size=len(servers))
    queue_cap = np.full(cx.n_nodes, 100.0)
    queue_cap[servers] = rng.uniform(18.0, 32.0, size=len(servers))
    link_cap = rng.uniform(2.8, 5.2, size=cx.n_edges)
    workflows = all_faces[:spec.K]
    plant = Plant(cx, speed, queue_cap, link_cap, workflows, gateways, servers)

    deadline_scale, loaded = _regime_parameters(regime)
    arrivals = np.sort(rng.uniform(0.0, 0.38, size=spec.K))
    tasks: list[Task] = []
    median_speed = float(np.median(speed[servers]))
    median_link = float(np.median(link_cap))
    server_set = set(servers)
    for k in range(spec.K):
        face = workflows[k]
        origin = next(v for v in face if v not in server_set)
        stage_load = rng.uniform(0.65, 1.55, size=len(face))
        data_size = rng.uniform(0.22, 0.76, size=len(face))
        expected_compute = float(np.sum(stage_load)) / max(median_speed, 1e-9)
        expected_network = 2.5 * float(data_size[0]) / max(median_link, 1e-9)
        deadline = float(arrivals[k] + deadline_scale * (expected_compute + expected_network + 0.20))
        tasks.append(Task(k, k, float(arrivals[k]), deadline, stage_load, data_size, int(origin)))

    link_state = np.zeros(cx.n_edges)
    server_state = np.zeros(cx.n_nodes)
    if loaded:
        decision_time = float(max(arrivals))
        link_state = decision_time + rng.uniform(0.0, 0.16, size=cx.n_edges)
        server_state[servers] = decision_time + rng.uniform(0.0, 0.35, size=len(servers))

    kwargs = {
        "batch_size": spec.K,
        "routing_window": 1.0,
        "candidate_pool": None,
        "max_coordinate_passes": 3,
        "deadline_penalty": 8.0,
        "weight_network": 0.25,
        "weight_energy": 0.02,
        "backlog_cost": 1.0,
        "congestion_weight": 1.0,
        "control_fraction": 0.15,
        "search_solver_tol": 1e-7,
        "final_solver_tol": 1e-7,
        "precomputed_harmonic": Hs,
    }
    return plant, tasks, kwargs, link_state, server_state


def make_engine(plant: Plant, kwargs: dict, link_state: np.ndarray, server_state: np.ndarray, *, pairwise: bool = False) -> DynamicHarmonicOffloadingEngine:
    eng = DynamicHarmonicOffloadingEngine(
        plant,
        pairwise_refinement=pairwise,
        max_pairwise_passes=2,
        **kwargs,
    )
    eng._link_available = np.asarray(link_state, float).copy()
    eng._server_available = np.asarray(server_state, float).copy()
    return eng


def _record(ev, tasks: Sequence[Task], placement: tuple[int, ...]) -> PlacementRecord:
    deadlines = np.asarray([t.deadline for t in tasks], float)
    return PlacementRecord(
        placement=placement,
        objective=float(ev.objective),
        misses=int(np.sum(ev.completion > deadlines)),
        p95_latency=float(np.percentile(ev.latency, 95)),
        mean_latency=float(np.mean(ev.latency)),
        routing_objective=float(ev.routing.objective),
        capacity_violation=float(ev.routing.capacity_violation),
        equality_violation=float(ev.routing.equality_violation),
    )


def enumerate_landscape(eng: DynamicHarmonicOffloadingEngine, tasks: Sequence[Task]) -> dict[tuple[int, ...], PlacementRecord]:
    ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    decision_time = max(float(t.arrival) for t in ordered)
    landscape: dict[tuple[int, ...], PlacementRecord] = {}
    for placement in itertools.product(eng.plant.servers, repeat=len(ordered)):
        placement = tuple(int(x) for x in placement)
        ev = eng._evaluate(ordered, placement, decision_time, solver_tol=1e-7)
        if ev.feasible:
            landscape[placement] = _record(ev, ordered, placement)
    return landscape


def cached_coordinate_search(eng: DynamicHarmonicOffloadingEngine, tasks: Sequence[Task], landscape: dict[tuple[int, ...], PlacementRecord]) -> tuple[tuple[int, ...], int]:
    ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    decision_time = max(float(t.arrival) for t in ordered)
    placement = eng._initial_placement(ordered, decision_time)
    if placement not in landscape:
        placement = min(landscape, key=lambda p: landscape[p].objective)
    evaluations = 1
    for _ in range(eng.max_coordinate_passes):
        changed = False
        for k, task in enumerate(ordered):
            best = placement
            for server in eng._candidate_servers(task, decision_time):
                if server == placement[k]:
                    continue
                trial = list(placement)
                trial[k] = int(server)
                trial_t = tuple(trial)
                evaluations += 1
                if trial_t in landscape and landscape[trial_t].objective < landscape[best].objective - 1e-9:
                    best = trial_t
            if best != placement:
                placement = best
                changed = True
        if not changed:
            break
    return placement, evaluations


def cached_pairwise_search(eng: DynamicHarmonicOffloadingEngine, tasks: Sequence[Task], landscape: dict[tuple[int, ...], PlacementRecord], start: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
    ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
    decision_time = max(float(t.arrival) for t in ordered)
    placement = start
    evaluations = 0
    for _ in range(2):
        best = placement
        for i in range(len(ordered)):
            cand_i = eng._candidate_servers(ordered[i], decision_time)
            for j in range(i + 1, len(ordered)):
                cand_j = eng._candidate_servers(ordered[j], decision_time)
                for si in cand_i:
                    for sj in cand_j:
                        if si == placement[i] and sj == placement[j]:
                            continue
                        trial = list(placement)
                        trial[i] = int(si)
                        trial[j] = int(sj)
                        trial_t = tuple(trial)
                        evaluations += 1
                        if trial_t in landscape and landscape[trial_t].objective < landscape[best].objective - 1e-9:
                            best = trial_t
        if best == placement:
            break
        placement = best
    return placement, evaluations


def run_placement_registry() -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    engine_audit: list[dict] = []
    audit_keys = {("S9", "nominal", 700), ("S9", "tight_loaded", 701), ("S12", "nominal", 700), ("S12", "tight_loaded", 701)}
    for spec in PLACEMENT_SPECS:
        for regime in PLACEMENT_REGIMES:
            for seed in spec.seeds:
                plant, tasks, kwargs, link_state, server_state = build_small_instance(spec, seed, regime)
                eng = make_engine(plant, kwargs, link_state, server_state)
                landscape = enumerate_landscape(eng, tasks)
                if not landscape:
                    raise RuntimeError(f"no feasible placements for {spec.name}/{regime}/{seed}")
                global_place = min(landscape, key=lambda p: (landscape[p].objective, p))
                coord_place, coord_evals = cached_coordinate_search(eng, tasks, landscape)
                pair_place, pair_evals = cached_pairwise_search(eng, tasks, landscape, coord_place)
                g = landscape[global_place]
                c = landscape[coord_place]
                p = landscape[pair_place]
                denom = max(abs(g.objective), 1e-12)
                rows.append({
                    "scale": spec.name,
                    "regime": regime,
                    "seed": seed,
                    "n_nodes": plant.cx.n_nodes,
                    "n_edges": plant.cx.n_edges,
                    "n_faces": plant.cx.n_faces,
                    "beta_1": harmonic_basis(plant.cx).beta_1,
                    "K": spec.K,
                    "n_servers": len(plant.servers),
                    "n_total_placements": len(plant.servers) ** spec.K,
                    "n_feasible_placements": len(landscape),
                    "global_placement": ";".join(map(str, global_place)),
                    "coordinate_placement": ";".join(map(str, coord_place)),
                    "pairwise_placement": ";".join(map(str, pair_place)),
                    "global_objective": g.objective,
                    "coordinate_objective": c.objective,
                    "pairwise_objective": p.objective,
                    "coordinate_relative_gap": (c.objective - g.objective) / denom,
                    "pairwise_relative_gap": (p.objective - g.objective) / denom,
                    "coordinate_global_hit": int((c.objective - g.objective) / denom <= 1e-5),
                    "pairwise_global_hit": int((p.objective - g.objective) / denom <= 1e-5),
                    "coordinate_miss_gap": c.misses - g.misses,
                    "pairwise_miss_gap": p.misses - g.misses,
                    "coordinate_p95_gap_s": c.p95_latency - g.p95_latency,
                    "pairwise_p95_gap_s": p.p95_latency - g.p95_latency,
                    "coordinate_evaluations": coord_evals,
                    "pairwise_additional_evaluations": pair_evals,
                    "max_capacity_violation": max(x.capacity_violation for x in landscape.values()),
                    "max_equality_violation": max(x.equality_violation for x in landscape.values()),
                })
                if (spec.name, regime, seed) in audit_keys:
                    direct = make_engine(plant, kwargs, link_state, server_state, pairwise=True)
                    batch = direct.decide_batch(tasks)
                    engine_audit.append({
                        "scale": spec.name,
                        "regime": regime,
                        "seed": seed,
                        "cached_pairwise_placement": ";".join(map(str, pair_place)),
                        "engine_pairwise_placement": ";".join(map(str, batch.placement)),
                        "placement_match": int(tuple(batch.placement) == pair_place),
                        "cached_pairwise_objective": p.objective,
                        "engine_pairwise_objective": batch.objective,
                        "relative_objective_gap": abs(batch.objective - p.objective) / max(abs(p.objective), 1e-12),
                        "pairwise_iterations": batch.pairwise_iterations,
                    })
    return rows, engine_audit



@dataclass
class DirectContext:
    eng: DynamicHarmonicOffloadingEngine
    tasks: tuple[Task, ...]
    placement: tuple[int, ...]
    decision_time: float
    commodities: list
    cost: object
    Xp: np.ndarray
    H: np.ndarray
    batch_capacity: np.ndarray
    link_capacity: np.ndarray
    backlog: np.ndarray
    volumes: np.ndarray
    arrivals: np.ndarray
    deadlines: np.ndarray

    @classmethod
    def build(cls, eng: DynamicHarmonicOffloadingEngine, tasks: Sequence[Task], placement: tuple[int, ...]) -> "DirectContext":
        ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
        decision_time = max(float(t.arrival) for t in ordered)
        commodities = eng._commodities(ordered, placement)
        cost = eng._routing_cost(decision_time, ordered, placement)
        bs = np.vstack([np.asarray(c.b, float) for c in commodities])
        cs = np.vstack([np.asarray(c.c, float) for c in commodities])
        Xp = eng._particular_operator.solve_many(bs, cs)
        return cls(
            eng=eng, tasks=ordered, placement=placement, decision_time=decision_time,
            commodities=commodities, cost=cost, Xp=Xp, H=eng._harmonic.H,
            batch_capacity=eng._batch_capacity(),
            link_capacity=np.maximum(np.asarray(eng.plant.link_capacity, float), 1e-9),
            backlog=np.maximum(eng._link_available - decision_time, 0.0),
            volumes=np.asarray([eng._task_volume(t) for t in ordered], float),
            arrivals=np.asarray([t.arrival for t in ordered], float),
            deadlines=np.asarray([t.deadline for t in ordered], float),
        )

    def X(self, alpha: np.ndarray) -> np.ndarray:
        A = np.asarray(alpha, float).reshape(len(self.tasks), self.H.shape[1])
        return self.Xp + A @ self.H.T

    def capacity_margin(self, alpha: np.ndarray) -> np.ndarray:
        return self.batch_capacity - self.cost.load(self.X(alpha))

    def metrics(self, alpha: np.ndarray) -> dict:
        A = np.asarray(alpha, float).reshape(len(self.tasks), self.H.shape[1])
        X = self.Xp + A @ self.H.T
        load = self.cost.load(X)
        capacity_violation = float(np.max(np.maximum(load - self.batch_capacity, 0.0)))
        edge_sojourn = self.backlog + load / self.link_capacity
        network_delay = np.sum((np.abs(X) / self.volumes[:, None]) * edge_sojourn[None, :], axis=1)
        network_finish = np.maximum(self.arrivals, self.decision_time) + network_delay
        temp_server = self.eng._server_available.copy()
        completion = np.zeros(len(self.tasks))
        for k, (task, server) in enumerate(zip(self.tasks, self.placement)):
            start = max(network_finish[k], temp_server[int(server)], task.arrival)
            completion[k] = start + self.eng._task_compute(task) / max(self.eng.plant.server_speed[int(server)], 1e-9)
            temp_server[int(server)] = completion[k]
        latency = completion - self.arrivals
        tardiness = np.maximum(completion - self.deadlines, 0.0)
        score = float(
            np.sum(latency)
            + self.eng.deadline_penalty * np.sum(tardiness)
            + self.eng.weight_network * self.cost.value(X)
            + self.eng.weight_energy * np.sum(load)
        )
        equality = 0.0
        for k, com in enumerate(self.commodities):
            equality = max(equality, float(np.linalg.norm(self.eng.plant.cx.B1 @ X[k] - com.b)))
            equality = max(equality, float(np.linalg.norm(self.eng.plant.cx.B2.T @ X[k] - com.c)))
        return {
            "score": score,
            "capacity_violation": capacity_violation,
            "equality_violation": equality,
            "misses": int(np.sum(completion > self.deadlines)),
            "p95_latency": float(np.percentile(latency, 95)),
            "mean_latency": float(np.mean(latency)),
            "mean_network_delay": float(np.mean(network_delay)),
            "routing_objective": float(self.cost.value(X)),
            "X": X,
            "alpha": A,
        }


def _direct_bounds(ctx: DirectContext) -> list[tuple[float, float]]:
    if ctx.H.shape[1] != 1:
        raise ValueError("R4-A5 direct reference is registered only for beta1=1")
    h = ctx.H[:, 0]
    bounds: list[tuple[float, float]] = []
    for k in range(ctx.Xp.shape[0]):
        lo, hi = -np.inf, np.inf
        for e, he in enumerate(h):
            if abs(he) <= 1e-12:
                continue
            a = (-ctx.batch_capacity[e] - ctx.Xp[k, e]) / he
            b = (ctx.batch_capacity[e] - ctx.Xp[k, e]) / he
            lo = max(lo, min(a, b))
            hi = min(hi, max(a, b))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
            raise RuntimeError("failed to derive finite harmonic bounds")
        bounds.append((float(lo), float(hi)))
    return bounds


def _penalised_score(ctx: DirectContext, z: np.ndarray) -> float:
    m = ctx.metrics(z)
    return m["score"] + 1e6 * m["capacity_violation"] ** 2 + 1e4 * m["capacity_violation"]


def _local_reference(ctx: DirectContext, bounds, seed: int, current_alpha: np.ndarray) -> tuple[np.ndarray, dict]:
    dim = len(bounds)
    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
    points = qmc.scale(sampler.random_base2(m=9), [b[0] for b in bounds], [b[1] for b in bounds])
    starts = [np.asarray(current_alpha, float).reshape(-1), np.zeros(dim)]
    scored = []
    for z in points:
        m = ctx.metrics(z)
        if m["capacity_violation"] <= 1e-8:
            scored.append((m["score"], np.asarray(z, float)))
    scored.sort(key=lambda x: x[0])
    starts.extend(z for _v, z in scored[:8])
    best_z = starts[0]
    best = ctx.metrics(best_z)
    for z0 in starts:
        result = minimize(
            lambda z: ctx.metrics(z)["score"], z0, method="SLSQP", bounds=bounds,
            constraints=[{"type": "ineq", "fun": ctx.capacity_margin}],
            options={"maxiter": 350, "ftol": 1e-11, "disp": False},
        )
        m = ctx.metrics(result.x)
        if m["capacity_violation"] <= 2e-7 and m["score"] < best["score"]:
            best_z, best = np.asarray(result.x, float), m
    return best_z, best


def _de_reference(ctx: DirectContext, bounds, seed: int) -> tuple[np.ndarray, dict]:
    de = differential_evolution(
        lambda z: _penalised_score(ctx, z), bounds, seed=seed, popsize=6,
        maxiter=55, tol=1e-8, polish=False, workers=1, updating="immediate",
    )
    polished = minimize(
        lambda z: ctx.metrics(z)["score"], de.x, method="SLSQP", bounds=bounds,
        constraints=[{"type": "ineq", "fun": ctx.capacity_margin}],
        options={"maxiter": 450, "ftol": 1e-12, "disp": False},
    )
    z = polished.x if polished.success else de.x
    return np.asarray(z, float), ctx.metrics(z)

def run_surrogate_registry() -> list[dict]:
    rows: list[dict] = []
    for regime in SURROGATE_REGIMES:
        for seed in SURROGATE_SPEC.seeds:
            plant, tasks, kwargs, link_state, server_state = build_small_instance(SURROGATE_SPEC, seed, regime)
            eng = make_engine(plant, kwargs, link_state, server_state)
            landscape = enumerate_landscape(eng, tasks)
            placement = min(landscape, key=lambda p: (landscape[p].objective, p))
            ordered = tuple(sorted(tasks, key=lambda t: (t.arrival, t.task_id)))
            decision_time = max(t.arrival for t in ordered)
            current = eng._evaluate(ordered, placement, decision_time, solver_tol=1e-9)
            ctx = DirectContext.build(eng, ordered, placement)
            bounds = _direct_bounds(ctx)
            z_local, local = _local_reference(ctx, bounds, 10_000 + seed, current.routing.alpha)
            if seed in SURROGATE_DE_AUDIT_SEEDS:
                z_de, de = _de_reference(ctx, bounds, 20_000 + seed)
                direct = local if local["score"] <= de["score"] else de
                de_score = de["score"]
                disagreement = abs(local["score"] - de["score"]) / max(abs(direct["score"]), 1e-12)
                de_audit = 1
            else:
                direct = local
                de_score = float("nan")
                disagreement = float("nan")
                de_audit = 0
            current_direct = ctx.metrics(current.routing.alpha)
            denom = max(abs(direct["score"]), 1e-12)
            rows.append({
                "scale": SURROGATE_SPEC.name,
                "regime": regime,
                "seed": seed,
                "placement": ";".join(map(str, placement)),
                "beta_1": harmonic_basis(plant.cx).beta_1,
                "K": SURROGATE_SPEC.K,
                "convex_score": current_direct["score"],
                "direct_score": direct["score"],
                "relative_score_gap": (current_direct["score"] - direct["score"]) / denom,
                "local_reference_score": local["score"],
                "de_reference_score": de_score,
                "de_audit": de_audit,
                "reference_relative_disagreement": disagreement,
                "convex_misses": current_direct["misses"],
                "direct_misses": direct["misses"],
                "miss_reduction": current_direct["misses"] - direct["misses"],
                "convex_p95_latency": current_direct["p95_latency"],
                "direct_p95_latency": direct["p95_latency"],
                "p95_latency_reduction_s": current_direct["p95_latency"] - direct["p95_latency"],
                "mean_latency_reduction_s": current_direct["mean_latency"] - direct["mean_latency"],
                "mean_network_delay_reduction_s": current_direct["mean_network_delay"] - direct["mean_network_delay"],
                "route_gap_l2": float(np.linalg.norm(current_direct["X"] - direct["X"])),
                "convex_capacity_violation": current_direct["capacity_violation"],
                "direct_capacity_violation": direct["capacity_violation"],
                "convex_equality_violation": current_direct["equality_violation"],
                "direct_equality_violation": direct["equality_violation"],
                "alpha_bound_0_low": bounds[0][0],
                "alpha_bound_0_high": bounds[0][1],
                "alpha_bound_1_low": bounds[1][0],
                "alpha_bound_1_high": bounds[1][1],
            })
    return rows


def summarise(placement_rows: list[dict], engine_audit: list[dict], surrogate_rows: list[dict]) -> dict:
    cgap = np.asarray([r["coordinate_relative_gap"] for r in placement_rows], float)
    pgap = np.asarray([r["pairwise_relative_gap"] for r in placement_rows], float)
    s_gap = np.asarray([r["relative_score_gap"] for r in surrogate_rows], float)
    s_dis = np.asarray([r["reference_relative_disagreement"] for r in surrogate_rows if int(r.get("de_audit", 0)) == 1], float)
    s_p95 = np.asarray([r["p95_latency_reduction_s"] for r in surrogate_rows], float)
    miss_red = np.asarray([r["miss_reduction"] for r in surrogate_rows], int)
    max_cap = max(
        max(float(r["max_capacity_violation"]) for r in placement_rows),
        max(max(float(r["convex_capacity_violation"]), float(r["direct_capacity_violation"])) for r in surrogate_rows),
    )
    max_eq = max(
        max(float(r["max_equality_violation"]) for r in placement_rows),
        max(max(float(r["convex_equality_violation"]), float(r["direct_equality_violation"])) for r in surrogate_rows),
    )
    gates = {
        "P1_all_feasible_and_residuals": bool(max_cap <= 2e-6 and max_eq <= 2e-7),
        "P2_pairwise_never_worse": bool(np.all(pgap <= cgap + 1e-10)),
        "P3_pairwise_median_gap_le_1e-5": bool(np.median(pgap) <= 1e-5),
        "P4_pairwise_worst_and_hit_rate": bool(np.max(pgap) <= 0.005 and np.mean(pgap <= 1e-5) >= 0.90),
        "P5_engine_matches_cached": bool(all(r["placement_match"] == 1 and r["relative_objective_gap"] <= 1e-5 for r in engine_audit)),
        "S1_reference_agreement": bool(np.max(s_dis) <= 1e-4),
        "S2_no_material_miss_reduction": bool(np.mean(miss_red > 0) <= 0.05 and np.sum(miss_red) <= 0),
        "S3_score_gap_small": bool(np.quantile(s_gap, 0.95) <= 0.0025 and np.max(s_gap) <= 0.01),
        "S4_p95_gain_below_10ms": bool(np.max(s_p95) <= 0.010),
        "S5_surrogate_residuals": bool(max_cap <= 2e-6 and max_eq <= 2e-7),
    }
    return {
        "protocol": {
            "placement_specs": [asdict(s) for s in PLACEMENT_SPECS],
            "placement_regimes": PLACEMENT_REGIMES,
            "surrogate_spec": asdict(SURROGATE_SPEC),
            "surrogate_regimes": SURROGATE_REGIMES,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
        },
        "placement": {
            "n_instances": len(placement_rows),
            "coordinate_global_hit_rate": float(np.mean(cgap <= 1e-5)),
            "pairwise_global_hit_rate": float(np.mean(pgap <= 1e-5)),
            "coordinate_mean_relative_gap": float(np.mean(cgap)),
            "coordinate_median_relative_gap": float(np.median(cgap)),
            "coordinate_worst_relative_gap": float(np.max(cgap)),
            "pairwise_mean_relative_gap": float(np.mean(pgap)),
            "pairwise_median_relative_gap": float(np.median(pgap)),
            "pairwise_worst_relative_gap": float(np.max(pgap)),
            "coordinate_instances_with_miss_gap": int(sum(r["coordinate_miss_gap"] > 0 for r in placement_rows)),
            "pairwise_instances_with_miss_gap": int(sum(r["pairwise_miss_gap"] > 0 for r in placement_rows)),
        },
        "surrogate": {
            "n_instances": len(surrogate_rows),
            "mean_relative_score_gap": float(np.mean(s_gap)),
            "p95_relative_score_gap": float(np.quantile(s_gap, 0.95)),
            "max_relative_score_gap": float(np.max(s_gap)),
            "max_reference_disagreement": float(np.max(s_dis)),
            "instances_with_miss_reduction": int(np.sum(miss_red > 0)),
            "aggregate_miss_reduction": int(np.sum(miss_red)),
            "mean_p95_latency_reduction_ms": float(1000.0 * np.mean(s_p95)),
            "max_p95_latency_reduction_ms": float(1000.0 * np.max(s_p95)),
            "max_capacity_violation": float(max_cap),
            "max_equality_violation": float(max_eq),
        },
        "gates": gates,
        "all_gates_pass": bool(all(gates.values())),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("no rows")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    require_registered_environment("r4a5_global_placement_surrogate.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="r4a5_results")
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    placement_rows, engine_audit = run_placement_registry()
    write_csv(out / "r4a5_placement_reference.csv", placement_rows)
    write_csv(out / "r4a5_pairwise_engine_audit.csv", engine_audit)
    surrogate_rows = run_surrogate_registry()
    write_csv(out / "r4a5_routing_surrogate.csv", surrogate_rows)
    summary = summarise(placement_rows, engine_audit, surrogate_rows)
    summary["elapsed_s"] = perf_counter() - started
    raw = json.dumps(summary, indent=2, sort_keys=True)
    (out / "r4a5_summary.json").write_text(raw + "\n", encoding="utf-8")
    print(raw)
    if not summary["all_gates_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

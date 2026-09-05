"""Alibaba Microservices 2021 trace adapter for frozen HARMONIC-COOP v3.

This module does not alter the HARMONIC-COOP placement or harmonic-routing
algorithm.  It maps the cleaned Alibaba trace catalog to the frozen IIoT plant:

* Alibaba supplies workflow arrivals, DAG shape and service CPU demand;
* representative Alibaba node traces supply exogenous server headroom;
* the IIoT plant supplies topology, capacities, deadlines and operational faces;
* Alibaba service motifs are never converted automatically into 2-cells.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import csv
import hashlib
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .dynamic_offloading import DynamicHarmonicOffloadingEngine
from .scenario import Plant, Task


PAYLOAD_BY_CLASS = {
    "small": 1.00,
    "medium": 1.35,
    "large": 1.70,
}


def _stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def _float(value: str | None, default: float = 0.0) -> float:
    try:
        return float(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _int(value: str | None, default: int = 0) -> int:
    try:
        return int(float(value)) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class WorkflowRecord:
    workflow_id: str
    arrival_offset_ms: int
    workflow_class: str
    service_count: int
    longest_depth: int
    branch_points: int
    service_depths: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class TraceReplayConfig:
    time_compression: float = 30.0
    max_workflows: int | None = None
    payload_multiplier: float = 1.0
    compute_multiplier: float = 1.0
    load_min: float = 0.10
    load_max: float = 0.50
    deadline_factor: float = 1.25
    deadline_constant: float = 0.60
    expected_hops: float = 2.5
    min_headroom: float = 0.20
    selection_mode: str = "contiguous"

    def validate(self) -> None:
        if self.time_compression <= 0:
            raise ValueError("time_compression must be positive")
        if self.max_workflows is not None and self.max_workflows <= 0:
            raise ValueError("max_workflows must be positive or None")
        if self.payload_multiplier <= 0 or self.compute_multiplier <= 0:
            raise ValueError("payload/compute multipliers must be positive")
        if not (0 < self.min_headroom <= 1):
            raise ValueError("min_headroom must be in (0, 1]")
        if self.selection_mode not in {"contiguous", "even"}:
            raise ValueError("selection_mode must be contiguous or even")


@dataclass
class AlibabaTraceCatalog:
    workflows: list[WorkflowRecord]
    cpu_percentile: dict[str, float]
    node_offsets_ms: np.ndarray
    node_cpu_by_id: dict[str, np.ndarray]
    node_ids: tuple[str, ...]
    trace_start_ms: int

    @classmethod
    def load(cls, folder: str | Path) -> "AlibabaTraceCatalog":
        folder = Path(folder)
        required = [
            "clean_workflow_catalog.csv",
            "clean_call_edges.csv",
            "service_profiles.csv",
            "representative_node_timeseries.csv",
        ]
        missing = [name for name in required if not (folder / name).exists()]
        if missing:
            raise FileNotFoundError(f"missing trace-adapter files: {missing}")

        service_depths: dict[str, dict[str, int]] = defaultdict(dict)
        with (folder / "clean_call_edges.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                wid = row["clean_workflow_id"]
                depth = max(_int(row.get("depth"), 1), 1)
                um = (row.get("um") or "").strip()
                dm = (row.get("dm") or "").strip()
                if um:
                    service_depths[wid][um] = min(service_depths[wid].get(um, depth - 1), depth - 1)
                if dm:
                    service_depths[wid][dm] = min(service_depths[wid].get(dm, depth), depth)

        workflows: list[WorkflowRecord] = []
        with (folder / "clean_workflow_catalog.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                wid = row["clean_workflow_id"]
                depths = service_depths.get(wid, {})
                if not depths:
                    continue
                workflows.append(
                    WorkflowRecord(
                        workflow_id=wid,
                        arrival_offset_ms=_int(row.get("arrival_offset_ms")),
                        workflow_class=(row.get("trace_workflow_class") or "small_chain").strip(),
                        service_count=_int(row.get("service_count"), len(depths)),
                        longest_depth=_int(row.get("longest_dependency_depth"), max(depths.values())),
                        branch_points=_int(row.get("branch_points"), 0),
                        service_depths=tuple(sorted(depths.items(), key=lambda kv: (kv[1], kv[0]))),
                    )
                )
        workflows.sort(key=lambda w: (w.arrival_offset_ms, w.workflow_id))
        if not workflows:
            raise ValueError("no usable workflows in cleaned catalog")

        cpu_values: list[tuple[str, float]] = []
        with (folder / "service_profiles.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = (row.get("msname") or "").strip()
                cpu = _float(row.get("cpu_mean"), np.nan)
                if name and np.isfinite(cpu):
                    cpu_values.append((name, cpu))
        if not cpu_values:
            raise ValueError("no service CPU profiles available")
        ordered = sorted(cpu_values, key=lambda kv: (kv[1], kv[0]))
        denom = max(len(ordered) - 1, 1)
        cpu_percentile = {name: rank / denom for rank, (name, _cpu) in enumerate(ordered)}

        per_node: dict[str, list[tuple[int, float]]] = defaultdict(list)
        trace_start = None
        with (folder / "representative_node_timeseries.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                node = (row.get("nodeid") or "").strip()
                off = _int(row.get("offset_ms"))
                cpu = float(np.clip(_float(row.get("node_cpu_usage"), 0.0), 0.0, 1.0))
                if node:
                    per_node[node].append((off, cpu))
                ts = _int(row.get("timestamp_ms"))
                trace_start = ts - off if trace_start is None else min(trace_start, ts - off)
        if not per_node:
            raise ValueError("no representative node timeseries available")
        for vals in per_node.values():
            vals.sort()
        common_offsets = sorted({off for vals in per_node.values() for off, _ in vals})
        offsets_arr = np.asarray(common_offsets, dtype=int)
        node_cpu: dict[str, np.ndarray] = {}
        for node, vals in per_node.items():
            by_off = {off: cpu for off, cpu in vals}
            last = vals[0][1]
            arr = []
            for off in common_offsets:
                if off in by_off:
                    last = by_off[off]
                arr.append(last)
            node_cpu[node] = np.asarray(arr, dtype=float)

        return cls(
            workflows=workflows,
            cpu_percentile=cpu_percentile,
            node_offsets_ms=offsets_arr,
            node_cpu_by_id=node_cpu,
            node_ids=tuple(sorted(node_cpu)),
            trace_start_ms=int(trace_start or 0),
        )

    def select_workflows(
        self, max_workflows: int | None, selection_mode: str = "contiguous"
    ) -> list[WorkflowRecord]:
        if max_workflows is None or max_workflows >= len(self.workflows):
            return list(self.workflows)
        if selection_mode == "contiguous":

            return list(self.workflows[:max_workflows])
        if selection_mode == "even":
            idx = np.linspace(0, len(self.workflows) - 1, num=max_workflows, dtype=int)
            return [self.workflows[int(i)] for i in idx]
        raise ValueError(f"unknown selection_mode={selection_mode}")

    def _stage_loads(self, wf: WorkflowRecord, cfg: TraceReplayConfig) -> np.ndarray:
        by_depth: dict[int, float] = defaultdict(float)
        for service, depth in wf.service_depths:
            pct = self.cpu_percentile.get(service, 0.5)
            load = cfg.load_min + (cfg.load_max - cfg.load_min) * pct
            by_depth[int(depth)] += load
        if not by_depth:
            return np.asarray([0.5 * cfg.compute_multiplier], dtype=float)
        max_depth = max(by_depth)
        values = [by_depth.get(depth, 0.05) for depth in range(max_depth + 1)]
        return cfg.compute_multiplier * np.asarray(values, dtype=float)

    @staticmethod
    def _size_label(workflow_class: str) -> str:
        prefix = workflow_class.split("_", 1)[0].lower()
        return prefix if prefix in PAYLOAD_BY_CLASS else "small"

    @staticmethod
    def _map_face(wf: WorkflowRecord, index_in_class: int, n_faces: int) -> int:
        if n_faces <= 0:
            raise ValueError("trace replay requires at least one operational IIoT face")
        offset = _stable_int(wf.workflow_class) % n_faces
        return int((offset + index_in_class) % n_faces)

    def make_tasks(
        self,
        plant: Plant,
        cfg: TraceReplayConfig,
    ) -> list[Task]:
        cfg.validate()
        selected = self.select_workflows(cfg.max_workflows, cfg.selection_mode)
        first_offset = min(w.arrival_offset_ms for w in selected)
        class_count: dict[str, int] = defaultdict(int)
        median_base_speed = float(np.median(plant.server_speed[plant.servers]))


        all_cpu = np.concatenate([self.node_cpu_by_id[n] for n in self.node_ids])
        median_headroom = max(1.0 - float(np.median(all_cpu)), cfg.min_headroom)
        expected_speed = max(median_base_speed * median_headroom, 1e-9)
        median_link = float(np.median(plant.link_capacity))
        server_set = set(plant.servers)

        tasks: list[Task] = []
        for task_id, wf in enumerate(selected):
            rank = class_count[wf.workflow_class]
            class_count[wf.workflow_class] += 1
            face_id = self._map_face(wf, rank, len(plant.workflows))
            face = plant.workflows[face_id]
            origin = next((node for node in face if node not in server_set), plant.gateways[0])
            arrival = ((wf.arrival_offset_ms - first_offset) / 1000.0) / cfg.time_compression
            stage_load = self._stage_loads(wf, cfg)
            payload = PAYLOAD_BY_CLASS[self._size_label(wf.workflow_class)] * cfg.payload_multiplier
            data_size = np.full(max(len(stage_load), 1), payload, dtype=float)
            expected_compute = float(np.sum(stage_load)) / expected_speed
            expected_network = cfg.expected_hops * payload / max(median_link, 1e-9)
            deadline = arrival + cfg.deadline_factor * (
                expected_compute + expected_network + cfg.deadline_constant
            )
            tasks.append(
                Task(
                    task_id=task_id,
                    workflow_id=face_id,
                    arrival=float(arrival),
                    deadline=float(deadline),
                    stage_load=stage_load,
                    data_size=data_size,
                    origin=int(origin),
                )
            )
        return tasks

    def background_assignment(self, plant: Plant, seed: int) -> "TraceBackground":
        rng = np.random.default_rng(90_000 + int(seed) + 13 * plant.n_nodes)
        ids = list(self.node_ids)
        rng.shuffle(ids)
        server_profiles = {
            int(server): ids[i % len(ids)]
            for i, server in enumerate(sorted(plant.servers))
        }
        return TraceBackground(
            offsets_ms=self.node_offsets_ms.copy(),
            node_cpu_by_id=self.node_cpu_by_id,
            server_profile_ids=server_profiles,
            base_speed=np.asarray(plant.server_speed, float).copy(),
            trace_origin_offset_ms=min(w.arrival_offset_ms for w in self.workflows),
        )


@dataclass
class TraceBackground:
    offsets_ms: np.ndarray
    node_cpu_by_id: dict[str, np.ndarray]
    server_profile_ids: dict[int, str]
    base_speed: np.ndarray
    trace_origin_offset_ms: int = 0

    def cpu_at(self, server: int, trace_offset_ms: int) -> float:
        node = self.server_profile_ids[int(server)]
        arr = self.node_cpu_by_id[node]
        idx = bisect_right(self.offsets_ms.tolist(), int(trace_offset_ms)) - 1
        idx = min(max(idx, 0), len(arr) - 1)
        return float(arr[idx])

    def effective_speed(
        self,
        decision_time: float,
        time_compression: float,
        min_headroom: float,
    ) -> np.ndarray:
        trace_offset_ms = self.trace_origin_offset_ms + int(round(decision_time * time_compression * 1000.0))
        speeds = self.base_speed.copy()
        for server in self.server_profile_ids:
            headroom = max(1.0 - self.cpu_at(server, trace_offset_ms), min_headroom)
            speeds[server] = self.base_speed[server] * headroom
        return speeds


class TraceAwareDynamicEngine(DynamicHarmonicOffloadingEngine):
    """Frozen HARMONIC-COOP engine with exogenous Alibaba background load.

    Only the plant's available server speed is refreshed before each batch. The
    placement objective, candidate generation, Hodge basis and routing solver
    are unchanged.
    """

    def __init__(
        self,
        *args,
        trace_background: TraceBackground,
        time_compression: float,
        min_headroom: float = 0.20,
        max_batch_span_s: float = 0.25,
        **kwargs,
    ) -> None:
        self.trace_background = trace_background
        self.trace_time_compression = float(time_compression)
        self.trace_min_headroom = float(min_headroom)
        self.trace_max_batch_span_s = float(max_batch_span_s)
        if self.trace_max_batch_span_s <= 0:
            raise ValueError("max_batch_span_s must be positive")
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        super().reset()
        self.plant.server_speed[:] = self.trace_background.base_speed

    def decide_batch(self, tasks: Sequence[Task]):
        decision_time = max(float(t.arrival) for t in tasks)
        self.plant.server_speed[:] = self.trace_background.effective_speed(
            decision_time,
            self.trace_time_compression,
            self.trace_min_headroom,
        )
        return super().decide_batch(tasks)
    def run(self, tasks: Sequence[Task]):
        """Process trace arrivals in bounded-span micro-batches.

        The core engine groups a synthetic stream by every ``batch_size`` tasks.
        On a sparse trace this can hold an early task until a much later third
        arrival, causing time compression to reduce rather than increase load.
        The adapter therefore permits a batch only when all tasks arrive within
        a fixed, method-independent span. Sparse arrivals are dispatched
        immediately as smaller batches.
        """
        ordered = sorted(tasks, key=lambda t: (t.arrival, t.task_id))
        if not ordered:
            return []
        batches = []
        group = [ordered[0]]
        for task in ordered[1:]:
            within_span = task.arrival - group[0].arrival <= self.trace_max_batch_span_s
            if len(group) < self.batch_size and within_span:
                group.append(task)
            else:
                batches.append(self.decide_batch(group))
                group = [task]
        if group:
            batches.append(self.decide_batch(group))
        return batches


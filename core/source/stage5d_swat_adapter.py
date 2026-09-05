"""SWaT workload adapter for the frozen HARMONIC-COOP v3 engine.

SWaT supplies chronological workflow activation only. The IIoT plant continues
supplying communication topology, operational faces, capacities and servers.
No attack label enters task creation, placement or routing.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from harmonic_coop import DynamicHarmonicOffloadingEngine, Plant, Task
from harmonic_coop.dynamic_offloading import InfeasibleBatchError
from stage5d_configs import (
    DEADLINE_CONSTANT_S,
    EXPECTED_HOPS,
    HASH_SALT,
    MAX_BATCH_SPAN_S,
    PRIORITY_EMISSION_WEIGHT,
    PRIORITY_SLACK,
    STAGE_WEIGHTS,
    TASK_RATE,
    WINDOW_SPACING_S,
)


def _unit_hash(text: str) -> float:
    value = int(hashlib.sha256((HASH_SALT + "|" + text).encode("utf-8")).hexdigest()[:16], 16)
    return value / float(16**16)


def _split_count(value) -> int:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    text = str(value).strip()
    return 0 if not text else len([x for x in text.split(";") if x])


@dataclass(frozen=True)
class SWaTTaskMeta:
    task_id: int
    window_id: str
    timestamp_utc: str
    stratum: str
    logical_workflow_id: str
    priority: str
    activity_score: float
    face_id: int
    coverage_floor: bool


@dataclass
class SWaTTraceCatalog:
    catalog: pd.DataFrame
    activity: pd.DataFrame
    strata: pd.DataFrame
    ordered_windows: tuple[str, ...]

    @classmethod
    def load(cls, folder: str | Path) -> "SWaTTraceCatalog":
        folder = Path(folder)
        required = [
            "swat_workflow_catalog.csv",
            "swat_workflow_activity_long.csv",
            "swat_window_strata.csv",
            "stage5d_mapping_audit.json",
        ]
        missing = [name for name in required if not (folder / name).exists()]
        if missing:
            raise FileNotFoundError(f"missing SWaT replay inputs: {missing}")

        catalog = pd.read_csv(folder / "swat_workflow_catalog.csv")
        activity = pd.read_csv(folder / "swat_workflow_activity_long.csv")
        strata = pd.read_csv(folder / "swat_window_strata.csv")
        activity["timestamp_utc"] = pd.to_datetime(activity["timestamp_utc"], utc=True)
        strata["timestamp_utc"] = pd.to_datetime(strata["timestamp_utc"], utc=True)
        strata = strata.sort_values("timestamp_utc").reset_index(drop=True)
        ordered_windows = tuple(strata["window_id"].astype(str))

        if len(catalog) != 20 or len(activity) != 5000 or len(strata) != 250:
            raise RuntimeError(
                f"unexpected SWaT dimensions: workflows={len(catalog)}, "
                f"activity={len(activity)}, windows={len(strata)}"
            )
        if activity.duplicated(["window_id", "workflow_id"]).any():
            raise RuntimeError("duplicate workflow-window activity rows")
        if not activity.groupby("window_id").size().eq(20).all():
            raise RuntimeError("each SWaT window must contain exactly 20 workflows")
        if strata["window_id"].duplicated().any() or not strata["timestamp_utc"].is_monotonic_increasing:
            raise RuntimeError("SWaT windows are not unique and chronological")
        values = activity[["sensor_score", "actuator_score", "activity_score"]].to_numpy(float)
        if not np.isfinite(values).all() or np.min(values) < -1e-12 or np.max(values) > 1 + 1e-12:
            raise RuntimeError("activity scores must be finite and in [0,1]")
        if not np.allclose(activity["activity_score"], np.maximum(activity["sensor_score"], activity["actuator_score"])):
            raise RuntimeError("workflow activity score contract is violated")
        return cls(catalog=catalog, activity=activity, strata=strata, ordered_windows=ordered_windows)

    def first_normal_windows(self, count: int) -> list[str]:
        rows = self.strata[self.strata["stratum"] == "normal"].head(int(count))
        if len(rows) != int(count):
            raise RuntimeError(f"requested {count} normal windows but only found {len(rows)}")
        return rows["window_id"].astype(str).tolist()

    def make_tasks(
        self,
        plant: Plant,
        demand_scale: float,
        include_windows: Sequence[str] | None = None,
        task_rate: float = TASK_RATE,
        window_spacing_s: float = WINDOW_SPACING_S,
    ) -> tuple[list[Task], dict[int, SWaTTaskMeta], dict[str, int]]:
        if demand_scale <= 0:
            raise ValueError("demand_scale must be positive")
        include = None if include_windows is None else set(str(x) for x in include_windows)
        rows = self.activity if include is None else self.activity[self.activity["window_id"].isin(include)]
        rows = rows.sort_values(["timestamp_utc", "workflow_id"]).copy()

        workflow_ids = sorted(self.catalog["workflow_id"].astype(str).tolist())
        workflow_rank = {wid: i for i, wid in enumerate(workflow_ids)}
        face_map = {wid: i % len(plant.workflows) for i, wid in enumerate(workflow_ids)}
        window_rank = {wid: i for i, wid in enumerate(self.ordered_windows)}
        stratum_by_window = dict(zip(self.strata["window_id"].astype(str), self.strata["stratum"].astype(str)))
        cat = self.catalog.set_index("workflow_id").to_dict("index")
        server_set = set(plant.servers)
        median_speed = float(np.median(plant.server_speed[plant.servers]))
        median_link = float(np.median(plant.link_capacity))
        base_stage_weights = np.asarray(STAGE_WEIGHTS, float)

        selected_records: list[tuple[object, bool]] = []
        selected_workflows: set[str] = set()
        for row in rows.itertuples(index=False):
            wid = str(row.workflow_id)
            priority = str(row.priority)
            probability = min(task_rate * float(row.activity_score) * PRIORITY_EMISSION_WEIGHT[priority], 1.0)
            if _unit_hash(f"{row.window_id}|{wid}") < probability:
                selected_records.append((row, False))
                selected_workflows.add(wid)




        if include is None:
            for wid in workflow_ids:
                if wid in selected_workflows:
                    continue
                subset = rows[rows["workflow_id"].astype(str) == wid]
                if subset.empty:
                    raise RuntimeError(f"workflow {wid} has no activity rows")
                max_idx = subset["activity_score"].astype(float).idxmax()
                fallback = rows.loc[max_idx]
                selected_records.append((fallback, True))

        selected_records.sort(
            key=lambda item: (
                pd.Timestamp(item[0].timestamp_utc),
                str(item[0].workflow_id),
                bool(item[1]),
            )
        )

        tasks: list[Task] = []
        metadata: dict[int, SWaTTaskMeta] = {}
        for row, coverage_floor in selected_records:
            wid = str(row.workflow_id)
            priority = str(row.priority)
            activity_score = float(row.activity_score)
            entry = cat[wid]
            n_sensors = _split_count(entry.get("available_sensors"))
            n_actuators = _split_count(entry.get("available_actuators"))
            complexity = float(np.clip(np.sqrt(max(n_sensors + n_actuators, 1) / 3.0), 0.8, 1.5))
            data_complexity = float(np.clip(np.sqrt(max(n_sensors, 1) / 2.0), 0.8, 1.5))

            face_id = int(face_map[wid])
            face = plant.workflows[face_id]
            origin = next((int(v) for v in face if int(v) not in server_set), int(plant.gateways[0]))
            total_compute = demand_scale * (0.65 + 1.35 * activity_score) * complexity
            payload = demand_scale * (0.75 + 1.25 * activity_score) * data_complexity
            weights = np.roll(base_stage_weights, workflow_rank[wid] % len(base_stage_weights))
            stage_load = total_compute * weights / np.sum(weights)
            data_size = payload * np.asarray([1.0, 0.8, 0.6, 0.4])
            arrival = float(window_rank[str(row.window_id)] * window_spacing_s)
            expected_service = (
                total_compute / max(median_speed, 1e-9)
                + EXPECTED_HOPS * payload / max(median_link, 1e-9)
                + DEADLINE_CONSTANT_S
            )
            deadline = arrival + PRIORITY_SLACK[priority] * expected_service
            task_id = len(tasks)
            tasks.append(
                Task(
                    task_id=task_id,
                    workflow_id=face_id,
                    arrival=arrival,
                    deadline=float(deadline),
                    stage_load=np.asarray(stage_load, float),
                    data_size=np.asarray(data_size, float),
                    origin=origin,
                )
            )
            metadata[task_id] = SWaTTaskMeta(
                task_id=task_id,
                window_id=str(row.window_id),
                timestamp_utc=pd.Timestamp(row.timestamp_utc).isoformat(),
                stratum=stratum_by_window[str(row.window_id)],
                logical_workflow_id=wid,
                priority=priority,
                activity_score=activity_score,
                face_id=face_id,
                coverage_floor=bool(coverage_floor),
            )
        if not tasks:
            raise RuntimeError("SWaT task adapter emitted no tasks")
        face_counts = {str(k): int(v) for k, v in pd.Series([m.face_id for m in metadata.values()]).value_counts().sort_index().items()}
        return tasks, metadata, face_counts



class BoundedBatchDynamicEngine(DynamicHarmonicOffloadingEngine):
    """Frozen core engine with method-independent chronological micro-batching."""

    def __init__(self, *args, max_batch_span_s: float = MAX_BATCH_SPAN_S, **kwargs):
        self.max_batch_span_s = float(max_batch_span_s)
        if self.max_batch_span_s <= 0:
            raise ValueError("max_batch_span_s must be positive")
        super().__init__(*args, **kwargs)

    def run(self, tasks: Sequence[Task]):
        """Run chronological bounded micro-batches with the frozen split rule.

        R5-A6 introduced deterministic decomposition for complete batches that
        are genuinely infeasible.  The trace-specific bounded batcher must
        preserve that rule rather than calling ``decide_batch`` directly.
        """
        ordered = sorted(tasks, key=lambda t: (t.arrival, t.task_id))
        if not ordered:
            return []
        batches = []

        def process(chunk: Sequence[Task], depth: int = 0) -> None:
            try:
                decision = self.decide_batch(chunk)
                decision.split_depth = int(depth)
                decision.original_batch_size = int(len(chunk))
                batches.append(decision)
            except InfeasibleBatchError:
                if not self.split_infeasible_batches or len(chunk) <= 1:
                    raise
                self._split_event_count += 1
                self._max_split_depth = max(self._max_split_depth, depth + 1)
                cut = (len(chunk) + 1) // 2
                process(chunk[:cut], depth + 1)
                process(chunk[cut:], depth + 1)

        group = [ordered[0]]
        for task in ordered[1:]:
            within_span = task.arrival - group[0].arrival <= self.max_batch_span_s
            if len(group) < self.batch_size and within_span:
                group.append(task)
            else:
                process(group, 0)
                group = [task]
        if group:
            process(group, 0)
        return batches

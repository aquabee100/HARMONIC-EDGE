from __future__ import annotations
from pathlib import Path
import ast
import numpy as np
import pandas as pd


def _array_value(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.asarray(v, dtype=float)
    s = str(v).strip()
    try:
        x = ast.literal_eval(s)
        if isinstance(x, (list, tuple)):
            return np.asarray(x, dtype=float)
    except Exception:
        pass
    return np.asarray([float(x) for x in s.split(";") if x.strip()], dtype=float)


def load_tasks(path: str | Path, *, r7_root: str | Path | None = None):
    if r7_root is not None:
        import sys
        src = Path(r7_root) / "source"
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
    from harmonic_coop.scenario import Task

    df = pd.read_csv(path)
    required = {
        "task_id", "workflow_id", "arrival_s", "deadline_s",
        "origin", "stage_load_units", "data_size_mb"
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"task CSV missing {sorted(missing)}")

    tasks = []
    for r in df.itertuples(index=False):
        tasks.append(
            Task(
                task_id=int(r.task_id),
                workflow_id=int(r.workflow_id),
                arrival=float(r.arrival_s),
                deadline=float(r.deadline_s),
                stage_load=_array_value(r.stage_load_units),
                data_size=_array_value(r.data_size_mb),
                origin=int(r.origin),
            )
        )
    return tasks

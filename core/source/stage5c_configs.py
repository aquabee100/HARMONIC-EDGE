"""Frozen validation configuration for the Alibaba Stage-5C trace adapter.

Seeds 240--242 are used only to select the replay compression factor on the
workflow-feasible particular-flow method. Seeds 250--252 are the small adapter
validation tranche. Confirmatory seeds 300--329 remain untouched.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from harmonic_coop import TraceReplayConfig
from stage3_configs import engine_kwargs

CALIBRATION_SEEDS = (240, 241, 242)
VALIDATION_SEEDS = (250, 251, 252)
CONFIRMATORY_SEEDS = tuple(range(300, 330))
SCALES = ("N30", "N60")
METHODS = ("particular", "harmonic")
CALIBRATION_FACTORS = (20.0, 21.0, 22.0, 23.0, 24.0)
CALIBRATION_WORKFLOWS = 333
MAX_VALIDATION_WORKFLOWS = 60
CENTRAL_PAYLOAD_MULTIPLIER = 1.0
COMPUTE_MULTIPLIER = 0.45
DEFAULT_COMPRESSION = 21.0
MAX_BATCH_SPAN_S = 0.25


def replay_config(
    *,
    time_compression: float = DEFAULT_COMPRESSION,
    max_workflows: int | None = MAX_VALIDATION_WORKFLOWS,
    payload_multiplier: float = CENTRAL_PAYLOAD_MULTIPLIER,
    selection_mode: str = "contiguous",
) -> TraceReplayConfig:
    return TraceReplayConfig(
        time_compression=time_compression,
        max_workflows=max_workflows,
        payload_multiplier=payload_multiplier,
        compute_multiplier=COMPUTE_MULTIPLIER,
        load_min=0.10,
        load_max=0.50,
        deadline_factor=1.25,
        deadline_constant=0.60,
        expected_hops=2.5,
        min_headroom=0.20,
        selection_mode=selection_mode,
    )


def config_payload() -> dict:
    return {
        "calibration_seeds": CALIBRATION_SEEDS,
        "validation_seeds": VALIDATION_SEEDS,
        "confirmatory_seeds_reserved": CONFIRMATORY_SEEDS,
        "scales": SCALES,
        "methods": METHODS,
        "calibration_factors": CALIBRATION_FACTORS,
        "calibration_workflows": CALIBRATION_WORKFLOWS,
        "max_validation_workflows": MAX_VALIDATION_WORKFLOWS,
        "central_payload_multiplier": CENTRAL_PAYLOAD_MULTIPLIER,
        "compute_multiplier": COMPUTE_MULTIPLIER,
        "default_replay": asdict(replay_config()),
        "max_batch_span_s": MAX_BATCH_SPAN_S,
        "engine": engine_kwargs(),
    }


def config_hash() -> str:
    raw = json.dumps(config_payload(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def release_hash(root: str | Path | None = None) -> str:
    root = Path(root or Path(__file__).resolve().parent)
    files = sorted((root / "harmonic_coop").glob("*.py"))
    files += [root / "stage3_configs.py", root / "stage5c_configs.py", root / "stage5c_run_validation.py"]
    h = hashlib.sha256()
    for path in files:
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]

"""Frozen configuration for HARMONIC-COOP Stage 5D SWaT replay."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

METHODS = ("particular", "harmonic")
SCALES = ("N30", "N60")

CALIBRATION_SEEDS = (600, 601, 602)
VALIDATION_SEEDS = (610, 611, 612)
CONFIRMATORY_SEEDS = tuple(range(700, 730))
CALIBRATION_FACTORS = (0.80, 0.90, 1.00, 1.10, 1.20)


NORMAL_MEAN_MISS_CEILING = 0.10
NORMAL_MAX_SEED_MISS_CEILING = 0.15
CALIBRATION_NORMAL_WINDOWS = 100

TASK_RATE = 0.08
WINDOW_SPACING_S = 0.10
MAX_BATCH_SPAN_S = 0.04
EXPECTED_HOPS = 2.5
DEADLINE_CONSTANT_S = 0.35

PRIORITY_EMISSION_WEIGHT = {
    "SAFETY": 1.30,
    "CRITICAL": 1.15,
    "HIGH": 1.00,
    "LOW": 0.80,
}
PRIORITY_SLACK = {
    "SAFETY": 1.05,
    "CRITICAL": 1.15,
    "HIGH": 1.35,
    "LOW": 1.75,
}
STAGE_WEIGHTS = (0.20, 0.30, 0.30, 0.20)
HASH_SALT = "HCOOP-SWAT-STAGE5D-V1"


@dataclass(frozen=True)
class FrozenReplayConfig:
    selected_demand_scale: float
    calibration_mean_miss: float
    calibration_max_seed_miss: float
    calibration_seeds: tuple[int, ...] = CALIBRATION_SEEDS
    validation_seeds: tuple[int, ...] = VALIDATION_SEEDS
    confirmatory_seeds: tuple[int, ...] = CONFIRMATORY_SEEDS
    task_rate: float = TASK_RATE
    window_spacing_s: float = WINDOW_SPACING_S
    max_batch_span_s: float = MAX_BATCH_SPAN_S
    mapping_version: str = "stage5d-swat-v1"
    source_workbook_sha256: str = "9e4f11b71e346d3d5bdd624c32623a984a421cd2eb2afbd18957939e1f33f494"

    def payload(self) -> dict:
        d = asdict(self)
        d["calibration_seeds"] = list(self.calibration_seeds)
        d["validation_seeds"] = list(self.validation_seeds)
        d["confirmatory_seeds"] = list(self.confirmatory_seeds)
        d["methods"] = list(METHODS)
        d["scales"] = list(SCALES)
        d["priority_emission_weight"] = PRIORITY_EMISSION_WEIGHT
        d["priority_slack"] = PRIORITY_SLACK
        d["stage_weights"] = list(STAGE_WEIGHTS)
        d["expected_hops"] = EXPECTED_HOPS
        d["deadline_constant_s"] = DEADLINE_CONSTANT_S
        d["hash_salt"] = HASH_SALT
        return d

    def config_hash(self) -> str:
        raw = json.dumps(self.payload(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    def write(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.payload() | {"config_hash": self.config_hash()}, indent=2), encoding="utf-8")


def load_frozen(path: str | Path) -> FrozenReplayConfig:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = FrozenReplayConfig(
        selected_demand_scale=float(d["selected_demand_scale"]),
        calibration_mean_miss=float(d["calibration_mean_miss"]),
        calibration_max_seed_miss=float(d["calibration_max_seed_miss"]),
        calibration_seeds=tuple(int(x) for x in d.get("calibration_seeds", CALIBRATION_SEEDS)),
        validation_seeds=tuple(int(x) for x in d.get("validation_seeds", VALIDATION_SEEDS)),
        confirmatory_seeds=tuple(int(x) for x in d.get("confirmatory_seeds", CONFIRMATORY_SEEDS)),
        task_rate=float(d.get("task_rate", TASK_RATE)),
        window_spacing_s=float(d.get("window_spacing_s", WINDOW_SPACING_S)),
        max_batch_span_s=float(d.get("max_batch_span_s", MAX_BATCH_SPAN_S)),
        mapping_version=str(d.get("mapping_version", "stage5d-swat-v1")),
        source_workbook_sha256=str(d.get("source_workbook_sha256", "")),
    )
    recorded = d.get("config_hash")
    if recorded and recorded != cfg.config_hash():
        raise RuntimeError(f"frozen configuration hash mismatch: recorded={recorded}, computed={cfg.config_hash()}")
    return cfg


def _hash_files(paths: list[Path], root: Path) -> str:
    root = root.resolve()
    labelled = []
    for path in paths:
        resolved = path.resolve()
        labelled.append((resolved.relative_to(root).as_posix(), resolved))
    h = hashlib.sha256()
    for label, path in sorted(labelled):
        h.update(label.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def core_hash(root: str | Path | None = None) -> str:
    root = Path(root or Path(__file__).resolve().parent)
    files = list((root / "harmonic_coop").glob("*.py")) + [root / "stage3_configs.py"]
    return _hash_files(files, root)


def adapter_hash(root: str | Path | None = None) -> str:
    root = Path(root or Path(__file__).resolve().parent)
    files = list(root.glob("stage5d_*.py"))
    files += list((root / "trace_data").glob("*.csv"))
    files += list((root / "trace_data").glob("*.json"))
    return _hash_files(files, root)

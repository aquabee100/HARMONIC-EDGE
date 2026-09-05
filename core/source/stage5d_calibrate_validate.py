"""Calibrate one normal-only SWaT demand scale and run the validation pilot."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from stage5d_configs import (
    CALIBRATION_FACTORS,
    CALIBRATION_NORMAL_WINDOWS,
    CALIBRATION_SEEDS,
    METHODS,
    NORMAL_MAX_SEED_MISS_CEILING,
    NORMAL_MEAN_MISS_CEILING,
    SCALES,
    VALIDATION_SEEDS,
    FrozenReplayConfig,
    adapter_hash,
    core_hash,
)
from stage5d_run_common import run_one
from stage5d_isolated import run_isolated
from stage5d_swat_adapter import SWaTTraceCatalog
from harmonic_coop.registered_environment import require_registered_environment


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choose_factor(rows: list[dict]) -> tuple[float, dict]:
    stats = {}
    eligible = []
    for factor in CALIBRATION_FACTORS:
        selected = [r for r in rows if float(r["demand_scale"]) == float(factor)]
        miss = [float(r["deadline_miss_rate"]) for r in selected]
        feasible = all(
            int(r["capacity_violations"]) == 0
            and int(r["workflow_violations"]) == 0
            and float(r["max_capacity_violation"]) <= 2e-6
            and float(r["max_workflow_violation"]) <= 2e-6
            for r in selected
        )
        stat = {
            "mean_deadline_miss_rate": float(np.mean(miss)),
            "max_seed_deadline_miss_rate": float(np.max(miss)),
            "feasible": bool(feasible),
        }
        stats[str(factor)] = stat
        if (
            feasible
            and stat["mean_deadline_miss_rate"] <= NORMAL_MEAN_MISS_CEILING
            and stat["max_seed_deadline_miss_rate"] <= NORMAL_MAX_SEED_MISS_CEILING
        ):
            eligible.append(float(factor))
    if not eligible:
        raise RuntimeError(f"no calibration factor satisfies the registered normal-only limits: {stats}")
    return max(eligible), stats


def main() -> None:
    require_registered_environment("stage5d_calibrate_validate.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", default="trace_data")
    ap.add_argument("--output-dir", default="stage5d_validation")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    catalog = SWaTTraceCatalog.load(args.trace_dir)
    normal_windows = catalog.first_normal_windows(CALIBRATION_NORMAL_WINDOWS)

    calibration_rows = []
    for factor in CALIBRATION_FACTORS:
        for seed in CALIBRATION_SEEDS:
            row, _, _ = run_one(
                catalog, "N30", seed, "particular", factor,
                config_hash="calibration", include_windows=normal_windows,
            )
            calibration_rows.append(row)
            print(
                f"calibration factor={factor:g} seed={seed}: "
                f"miss={row['deadline_miss_rate']:.4f}, tasks={row['n_tasks']}",
                flush=True,
            )
    write_rows(out / "stage5d_calibration.csv", calibration_rows)
    selected, calibration_stats = choose_factor(calibration_rows)
    selected_rows = [r for r in calibration_rows if float(r["demand_scale"]) == selected]
    frozen = FrozenReplayConfig(
        selected_demand_scale=selected,
        calibration_mean_miss=float(np.mean([r["deadline_miss_rate"] for r in selected_rows])),
        calibration_max_seed_miss=float(np.max([r["deadline_miss_rate"] for r in selected_rows])),
    )
    frozen_path = out / "stage5d_frozen_config.json"
    frozen.write(frozen_path)
    print(f"Frozen demand scale: {selected:g}; config={frozen.config_hash()}", flush=True)

    validation_rows = []
    validation_strata = []
    validation_priority = []
    for scale in SCALES:
        for seed in VALIDATION_SEEDS:
            for method in METHODS:
                row, strata_rows, priority_rows = run_isolated(
                    args.trace_dir, scale, seed, method, selected,
                    frozen.config_hash(), out / "_isolated_tmp",
                )
                validation_rows.append(row)
                validation_strata.extend(strata_rows)
                validation_priority.extend(priority_rows)
                print(
                    f"validation {scale} seed={seed} {method}: "
                    f"miss={row['deadline_miss_rate']:.4f}, "
                    f"p95={row['p95_latency']:.4f}, net={row['mean_network_delay']:.4f}",
                    flush=True,
                )
    write_rows(out / "stage5d_validation.csv", validation_rows)
    write_rows(out / "stage5d_validation_strata.csv", validation_strata)
    write_rows(out / "stage5d_validation_priority.csv", validation_priority)

    manifest = {
        "stage": "5D_SWaT_calibration_and_validation",
        "selected_demand_scale": selected,
        "normal_mean_miss_ceiling": NORMAL_MEAN_MISS_CEILING,
        "normal_max_seed_miss_ceiling": NORMAL_MAX_SEED_MISS_CEILING,
        "calibration_normal_windows": CALIBRATION_NORMAL_WINDOWS,
        "calibration_stats": calibration_stats,
        "calibration_seeds": list(CALIBRATION_SEEDS),
        "validation_seeds": list(VALIDATION_SEEDS),
        "confirmatory_seeds_untouched": list(range(700, 730)),
        "config_hash": frozen.config_hash(),
        "core_hash": core_hash(),
        "adapter_hash": adapter_hash(),
    }
    (out / "stage5d_validation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Stage 5D calibration and validation execution: COMPLETE")


if __name__ == "__main__":
    main()

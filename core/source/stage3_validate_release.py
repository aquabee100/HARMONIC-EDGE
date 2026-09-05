"""Release validation for the Stage-3 harness."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from harmonic_coop import betti_1
from stage3_configs import SCALES, build_stage3_plant, config_hash, release_hash
from harmonic_coop.registered_environment import require_registered_environment


def main() -> None:
    require_registered_environment("stage3_validate_release.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-dir", default="stage3_results")
    args = ap.parse_args()
    checks = {}
    for name, spec in SCALES.items():
        plant, hotspots = build_stage3_plant(name, 0)
        checks[f"{name}_chain_residual"] = plant.cx.check_chain_complex()
        checks[f"{name}_beta_1"] = betti_1(plant.cx)
        checks[f"{name}_beta_target"] = spec.target_beta_1
        checks[f"{name}_hotspot_faces"] = len(hotspots)
    test = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=Path(__file__).resolve().parent,
        env={**__import__("os").environ, "PYTHONPATH": "."},
        capture_output=True, text=True,
    )
    checks["pytest_returncode"] = test.returncode
    checks["pytest_stdout"] = test.stdout
    checks["config_hash"] = config_hash()
    checks["release_hash"] = release_hash()
    checks["passed"] = test.returncode == 0 and all(
        checks[f"{n}_beta_1"] == checks[f"{n}_beta_target"] for n in SCALES
    )
    out = Path(args.result_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "stage3_release_validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    if not checks["passed"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
